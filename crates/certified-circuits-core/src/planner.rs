use crate::backward::{Descent, OperatorPass};
use crate::certificate::{
    Certificate, FrameErrors, Problem, Settings, by_layer, decide, evaluate_layer, meet,
    open_ledger, state_only,
};
use crate::cost::{Cost, Meter};
use crate::cross::count_nodes;
use crate::error::Result;
use crate::forward::StatePass;
use crate::ledger::NormBound;
use serde::{Deserialize, Serialize};

pub const LADDER: [(usize, f64); 6] = [
    (4, 1e-2),
    (8, 3e-3),
    (16, 1e-3),
    (32, 3e-4),
    (64, 1e-4),
    (128, 3e-5),
];

pub const PATIENCE: f64 = 1.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Goal {
    #[default]
    Label,
    HalfWidth(f64),
}

impl Goal {
    fn reached(self, outcome: &Outcome) -> bool {
        match self {
            Self::Label => outcome.certified(),
            Self::HalfWidth(target) => outcome.half_width() <= target,
        }
    }

    fn useful_width(self, estimate: f64, threshold: f64) -> f64 {
        match self {
            Self::Label => (estimate - threshold).abs(),
            Self::HalfWidth(target) => target,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Budget {
    pub goal: Goal,
    pub max_bond: usize,
    pub max_terms: usize,
    pub seconds: f64,
    pub norm_bound: NormBound,
    pub free_meeting: bool,
    pub cross_terms: bool,
    pub patience: f64,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            goal: Goal::Label,
            max_bond: 128,
            max_terms: 500_000,
            seconds: 60.0,
            norm_bound: NormBound::default(),
            free_meeting: true,
            cross_terms: true,
            patience: PATIENCE,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Outcome {
    pub lower: f64,
    pub upper: f64,
    pub label: Option<i8>,
    pub levels: usize,
    pub best: Option<Certificate>,
    pub cost: Cost,
}

impl Outcome {
    pub fn certified(&self) -> bool {
        self.label.is_some()
    }

    pub fn estimate(&self) -> f64 {
        0.5 * (self.lower + self.upper)
    }

    pub fn half_width(&self) -> f64 {
        0.5 * (self.upper - self.lower)
    }

    fn absorb(&mut self, certificate: Certificate, threshold: f64, goal: Goal) -> bool {
        self.lower = self.lower.max(certificate.lower());
        self.upper = self.upper.min(certificate.upper());
        self.label = decide(self.lower, self.upper, threshold);
        if self
            .best
            .as_ref()
            .is_none_or(|best| certificate.half_width < best.half_width)
        {
            self.best = Some(certificate);
        }
        goal.reached(self)
    }
}

pub fn certify(problem: &Problem, budget: Budget) -> Result<Outcome> {
    let norm = budget.norm_bound.of(problem.observable.terms());
    let mut outcome = Outcome {
        lower: -norm,
        upper: norm,
        label: decide(-norm, norm, problem.threshold),
        levels: 0,
        best: None,
        cost: Cost::default(),
    };
    let mut meter = Meter::with_limit(budget.seconds);
    let mut previous = None;
    for (rung, (max_bond, cutoff)) in LADDER.into_iter().enumerate() {
        if max_bond > budget.max_bond || budget.goal.reached(&outcome) || meter.exhausted() {
            break;
        }
        outcome.levels += 1;
        let settings = Settings {
            max_bond,
            cutoff,
            max_terms: budget.max_terms,
            norm_bound: budget.norm_bound,
        };
        let next = LADDER
            .get(rung + 1)
            .map(|&(bond, _)| bond)
            .filter(|&bond| bond <= budget.max_bond);
        climb(
            problem,
            budget,
            settings,
            next,
            &mut previous,
            &mut meter,
            &mut outcome,
        )?;
    }
    outcome.cost = meter.cost;
    Ok(outcome)
}

fn climb(
    problem: &Problem,
    budget: Budget,
    settings: Settings,
    next_bond: Option<usize>,
    previous: &mut Option<f64>,
    meter: &mut Meter,
    outcome: &mut Outcome,
) -> Result<()> {
    let circuit = &problem.circuit;
    let before = meter.cost.seconds();
    let Some(states) = StatePass::run(circuit, &problem.initial, settings.max_bond, meter)? else {
        return Ok(());
    };
    let quick = state_only(problem, settings, &states, meter)?;
    let useful_width = budget.goal.useful_width(quick.estimate, problem.threshold);
    if outcome.absorb(quick, problem.threshold, budget.goal) {
        return Ok(());
    }
    let spent = meter.cost.seconds() - before;
    let seen = previous
        .replace(spent)
        .map_or(f64::INFINITY, |last| spent / last);
    let mut stage = match next_bond {
        Some(bond) => {
            let growth = sweep_work(circuit.qubits(), bond)
                / sweep_work(circuit.qubits(), settings.max_bond);
            meter.capped(budget.patience * spent * growth.min(seen))
        }
        None => *meter,
    };
    let finished = refine(
        problem,
        budget,
        settings,
        &states,
        useful_width,
        &mut stage,
        outcome,
    );
    meter.cost = stage.cost;
    finished
}

fn sweep_work(qubits: usize, max_bond: usize) -> f64 {
    (1..qubits)
        .map(|cut| {
            let full = 1usize << cut.min(qubits - cut).min(62);
            (full.min(max_bond) as f64).powi(3)
        })
        .sum::<f64>()
        .max(1.0)
}

fn refine(
    problem: &Problem,
    budget: Budget,
    settings: Settings,
    states: &StatePass,
    useful_width: f64,
    meter: &mut Meter,
    outcome: &mut Outcome,
) -> Result<()> {
    let circuit = &problem.circuit;
    let mut operators = OperatorPass::new(
        circuit,
        &problem.observable,
        settings.cutoff,
        settings.norm_bound,
        settings.max_terms,
    );
    while operators.descend(circuit, meter)? == Descent::Reached {
        let boundary = &operators.boundaries()[operators.boundaries().len() - 1];
        if !budget.free_meeting && boundary.layer != 0 {
            continue;
        }
        let width =
            2.0 * states.checkpoint(boundary.layer).error * boundary.norm + boundary.discarded;
        if width >= useful_width {
            continue;
        }
        let errors = FrameErrors::measure(circuit, states, operators.entries(), meter)?;
        let Some(meeting) = meet(problem, states, boundary, meter)? else {
            return Ok(());
        };
        let ledger = open_ledger(operators.entries(), &errors, boundary.layer);
        let certificate =
            Certificate::assemble(problem.threshold, meeting, ledger, settings, meter.cost)?;
        if outcome.absorb(certificate, problem.threshold, budget.goal) {
            return Ok(());
        }
    }
    if !budget.cross_terms || meter.exhausted() {
        return Ok(());
    }
    buy_cross_terms(
        problem,
        budget,
        settings,
        states,
        &operators,
        useful_width,
        meter,
        outcome,
    )
}

struct Offer {
    layer: usize,
    members: Vec<usize>,
    gain: f64,
    work: f64,
}

#[allow(clippy::too_many_arguments)]
fn buy_cross_terms(
    problem: &Problem,
    budget: Budget,
    settings: Settings,
    states: &StatePass,
    operators: &OperatorPass,
    useful_width: f64,
    meter: &mut Meter,
    outcome: &mut Outcome,
) -> Result<()> {
    let entries = operators.entries();
    let errors = FrameErrors::measure(&problem.circuit, states, entries, meter)?;
    let offers: Vec<Offer> = by_layer(entries)
        .into_iter()
        .map(|(layer, members)| {
            let worthwhile: Vec<usize> = members
                .into_iter()
                .filter(|&index| 2.0 * errors.of(index) < 1.0)
                .collect();
            let state = &states.checkpoint(layer).state;
            let cube = (state.max_bond() as f64).powi(3);
            Offer {
                layer,
                gain: worthwhile
                    .iter()
                    .map(|&i| (1.0 - 2.0 * errors.of(i)) * entries[i].bound)
                    .sum(),
                work: worthwhile
                    .iter()
                    .map(|&i| count_nodes(state, &entries[i].terms) as f64 * cube)
                    .sum(),
                members: worthwhile,
            }
        })
        .filter(|offer| offer.gain > 0.0)
        .collect();

    let mut choice = None;
    for boundary in operators.boundaries() {
        if !budget.free_meeting && boundary.layer != 0 {
            continue;
        }
        let checkpoint = states.checkpoint(boundary.layer);
        let reachable = offers.iter().filter(|offer| offer.layer >= boundary.layer);
        let (saved, crossing) = reachable.fold((0.0, 0.0), |(gain, work), offer| {
            (gain + offer.gain, work + offer.work)
        });
        let width = 2.0 * checkpoint.error * boundary.norm + boundary.discarded - saved;
        if width >= useful_width {
            continue;
        }
        let cube = (checkpoint.state.max_bond() as f64).powi(3);
        let work = crossing + count_nodes(&checkpoint.state, &boundary.terms) as f64 * cube;
        if choice.is_none_or(|(_, cheapest)| work < cheapest) {
            choice = Some((boundary, work));
        }
    }
    let Some((boundary, _)) = choice else {
        return Ok(());
    };
    let Some(meeting) = meet(problem, states, boundary, meter)? else {
        return Ok(());
    };
    let mut ledger = open_ledger(entries, &errors, boundary.layer);
    let mut queue: Vec<&Offer> = offers
        .iter()
        .filter(|offer| offer.layer >= boundary.layer)
        .collect();
    queue.sort_by(|a, b| (b.gain * a.work).total_cmp(&(a.gain * b.work)));
    for offer in queue {
        let Some(values) = evaluate_layer(
            &problem.circuit,
            states,
            entries,
            offer.layer,
            &offer.members,
            meter,
        )?
        else {
            return Ok(());
        };
        for (index, value) in values {
            ledger[index].evaluated = Some(value);
        }
        let certificate = Certificate::assemble(
            problem.threshold,
            meeting.clone(),
            ledger.clone(),
            settings,
            meter.cost,
        )?;
        if outcome.absorb(certificate, problem.threshold, budget.goal) {
            return Ok(());
        }
    }
    Ok(())
}
