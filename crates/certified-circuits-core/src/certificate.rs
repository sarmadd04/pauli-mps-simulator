use crate::backward::{Boundary, Descent, OperatorPass};
use crate::circuit::{Circuit, Observable};
use crate::cost::{Cost, Meter};
use crate::cross::expectation;
use crate::error::{Error, Result, finite};
use crate::forward::{StatePass, untouched};
use crate::ledger::{DiscardedTerms, NormBound};
use crate::mps::Mps;
use serde::{Deserialize, Serialize};

pub const ROUNDING_ALLOWANCE: f64 = 1e-8;
const VERIFICATION_TOLERANCE: f64 = 1e-9;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    StateOnly,
    OperatorOnly,
    MeetInTheMiddle,
    Product,
}

impl Method {
    pub const ALL: [Self; 4] = [
        Self::StateOnly,
        Self::OperatorOnly,
        Self::MeetInTheMiddle,
        Self::Product,
    ];
}

#[derive(Clone, Debug)]
pub struct Problem {
    pub circuit: Circuit,
    pub observable: Observable,
    pub initial: Mps,
    pub threshold: f64,
}

impl Problem {
    pub fn new(
        circuit: Circuit,
        observable: Observable,
        initial: Option<Mps>,
        threshold: f64,
    ) -> Result<Self> {
        circuit.validate()?;
        finite(threshold, "threshold")?;
        let mask = u64::MAX >> (64 - circuit.qubits());
        if observable
            .terms()
            .iter()
            .any(|(word, _)| word.support() & !mask != 0)
        {
            return Err(Error::QubitOutOfRange {
                qubit: 63,
                qubits: circuit.qubits(),
            });
        }
        let initial = initial.unwrap_or_else(|| Mps::zero_state(circuit.qubits()));
        if initial.qubits() != circuit.qubits() {
            return Err(Error::InitialState("it has the wrong number of qubits"));
        }
        Ok(Self {
            circuit,
            observable,
            initial,
            threshold,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    pub max_bond: usize,
    pub cutoff: f64,
    pub max_terms: usize,
    #[serde(default)]
    pub norm_bound: NormBound,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LedgerEntry {
    pub layer: usize,
    pub offset: usize,
    pub terms: usize,
    pub bound: f64,
    pub state_error: f64,
    pub evaluated: Option<f64>,
}

impl LedgerEntry {
    pub fn contribution(&self) -> f64 {
        match self.evaluated {
            Some(_) => 2.0 * self.state_error * self.bound,
            None => self.bound,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Meeting {
    pub layer: usize,
    pub state_error: f64,
    pub operator_norm: f64,
    pub operator_terms: usize,
    pub value: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Breakdown {
    pub meeting: f64,
    pub evaluated: f64,
    pub unevaluated: f64,
    pub rounding: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Certificate {
    pub estimate: f64,
    pub half_width: f64,
    pub threshold: f64,
    pub label: Option<i8>,
    pub meeting: Meeting,
    pub ledger: Vec<LedgerEntry>,
    pub settings: Settings,
    pub cost: Cost,
}

pub fn decide(lower: f64, upper: f64, threshold: f64) -> Option<i8> {
    if lower > threshold {
        Some(1)
    } else if upper < threshold {
        Some(-1)
    } else {
        None
    }
}

impl Certificate {
    pub fn assemble(
        threshold: f64,
        meeting: Meeting,
        ledger: Vec<LedgerEntry>,
        settings: Settings,
        cost: Cost,
    ) -> Result<Self> {
        let mut certificate = Self {
            estimate: 0.0,
            half_width: 0.0,
            threshold,
            label: None,
            meeting,
            ledger,
            settings,
            cost,
        };
        certificate.estimate = finite(certificate.recompute_estimate(), "estimate")?;
        certificate.half_width = finite(certificate.recompute_half_width(), "half-width")?;
        certificate.label = decide(certificate.lower(), certificate.upper(), threshold);
        Ok(certificate)
    }

    pub fn lower(&self) -> f64 {
        self.estimate - self.half_width
    }

    pub fn upper(&self) -> f64 {
        self.estimate + self.half_width
    }

    fn recompute_estimate(&self) -> f64 {
        let corrections: f64 = self.ledger.iter().filter_map(|entry| entry.evaluated).sum();
        self.meeting.value + corrections
    }

    pub fn breakdown(&self) -> Breakdown {
        let share = |evaluated: bool| {
            self.ledger
                .iter()
                .filter(|entry| entry.evaluated.is_some() == evaluated)
                .map(LedgerEntry::contribution)
                .sum()
        };
        Breakdown {
            meeting: 2.0 * self.meeting.state_error * self.meeting.operator_norm,
            evaluated: share(true),
            unevaluated: share(false),
            rounding: ROUNDING_ALLOWANCE,
        }
    }

    fn recompute_half_width(&self) -> f64 {
        let parts = self.breakdown();
        parts.meeting + parts.evaluated + parts.unevaluated + parts.rounding
    }

    pub fn verify(&self) -> Result<()> {
        let agrees = |a: f64, b: f64| (a - b).abs() <= VERIFICATION_TOLERANCE;
        let sound = |value: f64| value.is_finite() && value >= 0.0;
        if !sound(self.meeting.state_error)
            || !sound(self.meeting.operator_norm)
            || !self
                .ledger
                .iter()
                .all(|entry| sound(entry.bound) && sound(entry.state_error))
        {
            return Err(Error::Verification(
                "an error bound is negative or not finite",
            ));
        }
        if self
            .ledger
            .iter()
            .any(|entry| entry.layer < self.meeting.layer)
        {
            return Err(Error::Verification(
                "a ledger entry lies before the meeting layer",
            ));
        }
        if !agrees(self.estimate, self.recompute_estimate()) {
            return Err(Error::Verification("the estimate"));
        }
        if !agrees(self.half_width, self.recompute_half_width()) {
            return Err(Error::Verification("the half-width"));
        }
        if self.label != decide(self.lower(), self.upper(), self.threshold) {
            return Err(Error::Verification("the label"));
        }
        Ok(())
    }
}

pub(crate) struct FrameErrors {
    per_entry: Vec<f64>,
}

impl FrameErrors {
    pub(crate) fn measure(
        circuit: &Circuit,
        states: &StatePass,
        entries: &[DiscardedTerms],
        meter: &mut Meter,
    ) -> Result<Self> {
        let mut per_entry = vec![0.0; entries.len()];
        for (layer, members) in by_layer(entries) {
            if states.checkpoint(layer + 1).error == states.checkpoint(layer).error {
                for index in members {
                    per_entry[index] = states.checkpoint(layer).error;
                }
                continue;
            }
            let mut replay = states.replay(circuit, layer);
            for index in members {
                per_entry[index] = replay.error_at(entries[index].offset, &mut meter.cost)?;
            }
        }
        Ok(Self { per_entry })
    }

    pub(crate) fn of(&self, entry: usize) -> f64 {
        self.per_entry[entry]
    }
}

pub(crate) fn by_layer(entries: &[DiscardedTerms]) -> Vec<(usize, Vec<usize>)> {
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        match groups.last_mut() {
            Some((layer, members)) if *layer == entry.layer => members.push(index),
            _ => groups.push((entry.layer, vec![index])),
        }
    }
    for (_, members) in &mut groups {
        members.sort_unstable_by_key(|&index| entries[index].offset);
    }
    groups
}

pub(crate) fn evaluate_layer(
    circuit: &Circuit,
    states: &StatePass,
    entries: &[DiscardedTerms],
    layer: usize,
    members: &[usize],
    meter: &mut Meter,
) -> Result<Option<Vec<(usize, f64)>>> {
    let mut replay = states.replay(circuit, layer);
    let mut values = Vec::with_capacity(members.len());
    for &index in members {
        let frame = replay.frame(entries[index].offset, &mut meter.cost)?;
        match expectation(frame.state, &frame.locals, &entries[index].terms, meter)? {
            Some(value) => values.push((index, value)),
            None => return Ok(None),
        }
    }
    Ok(Some(values))
}

pub(crate) fn meet(
    problem: &Problem,
    states: &StatePass,
    boundary: &Boundary,
    meter: &mut Meter,
) -> Result<Option<Meeting>> {
    let checkpoint = states.checkpoint(boundary.layer);
    let locals = untouched(problem.circuit.qubits());
    let value = expectation(&checkpoint.state, &locals, &boundary.terms, meter)?;
    Ok(value.map(|value| Meeting {
        layer: boundary.layer,
        state_error: checkpoint.error,
        operator_norm: boundary.norm,
        operator_terms: boundary.terms.len(),
        value,
    }))
}

pub(crate) fn state_only(
    problem: &Problem,
    settings: Settings,
    states: &StatePass,
    meter: &mut Meter,
) -> Result<Certificate> {
    let locals = untouched(problem.circuit.qubits());
    let last = states.last();
    let mut free = Meter::unlimited();
    let value = expectation(&last.state, &locals, problem.observable.terms(), &mut free)?;
    meter.cost += free.cost;
    let meeting = Meeting {
        layer: problem.circuit.depth(),
        state_error: last.error,
        operator_norm: settings.norm_bound.of(problem.observable.terms()),
        operator_terms: problem.observable.terms().len(),
        value: value.unwrap_or_default(),
    };
    Certificate::assemble(problem.threshold, meeting, Vec::new(), settings, meter.cost)
}

fn trivial(problem: &Problem, settings: Settings, meter: &Meter) -> Result<Certificate> {
    let meeting = Meeting {
        layer: problem.circuit.depth(),
        state_error: 0.5,
        operator_norm: settings.norm_bound.of(problem.observable.terms()),
        operator_terms: 0,
        value: 0.0,
    };
    Certificate::assemble(problem.threshold, meeting, Vec::new(), settings, meter.cost)
}

pub fn certify_with(problem: &Problem, settings: Settings, method: Method) -> Result<Certificate> {
    let mut meter = Meter::unlimited();
    let circuit = &problem.circuit;
    if method == Method::OperatorOnly {
        return operator_only(problem, settings, &mut meter);
    }
    let Some(states) = StatePass::run(circuit, &problem.initial, settings.max_bond, &mut meter)?
    else {
        return trivial(problem, settings, &meter);
    };
    if method == Method::StateOnly {
        return state_only(problem, settings, &states, &mut meter);
    }

    let mut operators = OperatorPass::new(
        circuit,
        &problem.observable,
        settings.cutoff,
        settings.norm_bound,
        settings.max_terms,
    );
    while operators.descend(circuit, &mut meter)? == Descent::Reached {}
    let entries = operators.entries();
    let errors = FrameErrors::measure(circuit, &states, entries, &mut meter)?;
    let crossed = |index: usize| method == Method::Product && 2.0 * errors.of(index) < 1.0;
    let price = |index: usize| {
        let factor = if crossed(index) {
            2.0 * errors.of(index)
        } else {
            1.0
        };
        factor * entries[index].bound
    };
    let width = |boundary: &Boundary| {
        let discarded: f64 = (0..entries.len())
            .filter(|&index| entries[index].layer >= boundary.layer)
            .map(price)
            .sum();
        2.0 * states.checkpoint(boundary.layer).error * boundary.norm + discarded
    };
    let mut best = &operators.boundaries()[0];
    for boundary in operators.boundaries() {
        if width(boundary) < width(best) {
            best = boundary;
        }
    }
    let Some(meeting) = meet(problem, &states, best, &mut meter)? else {
        return trivial(problem, settings, &meter);
    };
    let mut ledger = open_ledger(entries, &errors, best.layer);
    for (layer, members) in by_layer(entries) {
        let wanted: Vec<usize> = members.into_iter().filter(|&i| crossed(i)).collect();
        if layer < best.layer || wanted.is_empty() {
            continue;
        }
        if let Some(values) = evaluate_layer(circuit, &states, entries, layer, &wanted, &mut meter)?
        {
            for (index, value) in values {
                ledger[index].evaluated = Some(value);
            }
        }
    }
    Certificate::assemble(problem.threshold, meeting, ledger, settings, meter.cost)
}

pub(crate) fn open_ledger(
    entries: &[DiscardedTerms],
    errors: &FrameErrors,
    meeting_layer: usize,
) -> Vec<LedgerEntry> {
    entries
        .iter()
        .enumerate()
        .take_while(|(_, entry)| entry.layer >= meeting_layer)
        .map(|(index, entry)| LedgerEntry {
            layer: entry.layer,
            offset: entry.offset,
            terms: entry.terms.len(),
            bound: entry.bound,
            state_error: errors.of(index),
            evaluated: None,
        })
        .collect()
}

fn operator_only(problem: &Problem, settings: Settings, meter: &mut Meter) -> Result<Certificate> {
    let circuit = &problem.circuit;
    let mut operators = OperatorPass::new(
        circuit,
        &problem.observable,
        settings.cutoff,
        settings.norm_bound,
        settings.max_terms,
    );
    while operators.descend(circuit, meter)? == Descent::Reached {}
    let deepest = &operators.boundaries()[operators.boundaries().len() - 1];
    if deepest.layer != 0 {
        return trivial(problem, settings, meter);
    }
    let locals = untouched(circuit.qubits());
    let Some(value) = expectation(&problem.initial, &locals, &deepest.terms, meter)? else {
        return trivial(problem, settings, meter);
    };
    let meeting = Meeting {
        layer: 0,
        state_error: 0.0,
        operator_norm: deepest.norm,
        operator_terms: deepest.terms.len(),
        value,
    };
    let ledger = operators
        .entries()
        .iter()
        .map(|entry| LedgerEntry {
            layer: entry.layer,
            offset: entry.offset,
            terms: entry.terms.len(),
            bound: entry.bound,
            state_error: 1.0,
            evaluated: None,
        })
        .collect();
    Certificate::assemble(problem.threshold, meeting, ledger, settings, meter.cost)
}
