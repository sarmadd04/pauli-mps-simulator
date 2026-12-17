# Certified Heisenberg–Schrödinger Simulation of Variational Quantum Circuits

**You say your model needs a quantum computer. Let my laptop try to prove you wrong.**

![Accuracy of four model families, and what it cost to certify them](results/figures/laptop/e3_families.png)

## An auditor's point of view

Someone hands you a trained quantum classifier. It encodes an image into a circuit, measures an observable, and the
sign of the average is the label. It was trained on a classical simulator, and it is presented as a step toward quantum
advantage. The obvious question is rarely asked: for *this* model and *this* input, could an ordinary computer have
given the same answer?

This tool tries to prove that it could. It takes one model and one input and returns an interval guaranteed to
contain the exact quantum value. Three answers are possible:

- the interval lies above zero: the label is **+1**, and no quantum computer was needed to know it,
- the interval lies below zero: the label is **-1**, likewise,
- the budget ran out first: **undecided**. Never a guess, never "probably".

Fast approximate simulators already exist, and most of them tell you they are *usually* right. An auditor cannot
sign that.

## How the proof works

Simulating a circuit classically means throwing things away, and there are two ends to throw from:

- **forward**, compress the state after every gate (a matrix product state, the Schrödinger picture),
- **backward**, pull the measured observable toward the input and drop its small terms (Pauli propagation, the
  Heisenberg picture).

Both come with an error bound, and on a deep circuit either bound alone is usually hopeless. So I run both until they
meet somewhere in the middle, and spend the remaining time computing what the dropped operator terms *would have said*
about the compressed state. Only the part that both sides got wrong remains, and it is bounded by the **product** of the
two errors. Small times small is very small.

A planner picks the meeting layer, the bond dimension and the cutoffs, and stops the moment the interval excludes zero.
Everything discarded goes into a ledger, and separate code can re-check a saved certificate from that ledger
without trusting the engine that wrote it.

## Does it survive contact with trained models?

First, is it ever wrong? Over <!--laptop|E1|instances;,d-->20,000<!----> random circuits compared with exact simulation, the interval
missed the exact value <!--laptop|E1|violations;d-->0<!----> times.

Then I trained <!--laptop|E3|models;d-->156<!----> classifiers with 8 to 16 qubits and asked for <!--laptop|E3|inputs;,d-->4,992<!----> proofs:

| Family | Accuracy | Certified within 1 s | Within 10 s |
|---|---|---|---|
| Data re-uploading, ring entangler | <!--laptop|E3|families|reupload-ring|test_accuracy|estimate;.0%-->87%<!----> | <!--laptop|E3|families|reupload-ring|certified_1s|estimate;.1%-->100.0%<!----> | <!--laptop|E3|families|reupload-ring|certified_10s|estimate;.1%-->100.0%<!----> |
| Data re-uploading, varying entangler | <!--laptop|E3|families|reupload-varying|test_accuracy|estimate;.0%-->87%<!----> | <!--laptop|E3|families|reupload-varying|certified_1s|estimate;.1%-->97.0%<!----> | <!--laptop|E3|families|reupload-varying|certified_10s|estimate;.1%-->100.0%<!----> |
| ZZ feature map, as usually written | <!--laptop|E3|families|zz-map|test_accuracy|estimate;.0%-->52%<!----> | <!--laptop|E3|families|zz-map|certified_1s|estimate;.1%-->100.0%<!----> | <!--laptop|E3|families|zz-map|certified_10s|estimate;.1%-->100.0%<!----> |
| ZZ feature map, narrowed | <!--laptop|E3|families|zz-map-narrow|test_accuracy|estimate;.0%-->84%<!----> | <!--laptop|E3|families|zz-map-narrow|certified_1s|estimate;.1%-->100.0%<!----> | <!--laptop|E3|families|zz-map-narrow|certified_10s|estimate;.1%-->100.0%<!----> |
| Quantum convolutional network | <!--laptop|E3|families|qcnn|test_accuracy|estimate;.0%-->97%<!----> | <!--laptop|E3|families|qcnn|certified_1s|estimate;.1%-->99.7%<!----> | <!--laptop|E3|families|qcnn|certified_10s|estimate;.1%-->100.0%<!----> |

Every label was proven. A model this small can also be simulated exactly, so on its own this table only says the method
works. Two things in it surprised me. The ZZ feature map as usually written learns nothing at these sizes, and training
is not to blame: nearly every pair of inputs becomes orthogonal, so even a support vector machine given the exact
quantum kernel scores between <!--laptop|E9|1|lowest_accuracy;.0%-->49%<!----> and <!--laptop|E9|1|highest_accuracy;.0%-->56%<!---->. With its angles shrunk to a quarter the same
kernel scores at least <!--laptop|E9|0.25|lowest_accuracy;.0%-->90%<!---->, and the trained circuit is still fully certified. And accuracy levels off around six
layers while the cost of a proof keeps climbing, so the extra depth buys difficulty and not skill. On every task an
ordinary support vector machine does about as well or better.

**Larger than exact simulation.** A convolutional network trained on 16 qubits keeps its weights when it grows, which
gives honest test cases where no state vector fits in memory:

| Qubits | Certified | Median CPU time |
|---|---|---|
| 16 | <!--laptop|E6|16|certified_fraction;.0%-->100%<!----> of <!--laptop|E6|16|inputs;d-->120<!----> | <!--laptop|E6|16|cpu_seconds|estimate;.2f-->0.09<!----> s |
| 32 | <!--laptop|E6|32|certified_fraction;.0%-->100%<!----> of <!--laptop|E6|32|inputs;d-->120<!----> | <!--laptop|E6|32|cpu_seconds|estimate;.2f-->0.31<!----> s |
| 64 | <!--laptop|E6|64|certified_fraction;.0%-->95%<!----> of <!--laptop|E6|64|inputs;d-->120<!----> | <!--laptop|E6|64|cpu_seconds|estimate;.2f-->2.38<!----> s |

The failures at 64 qubits sit next to the phase transition, where the model itself is undecided.

![Certified intervals across the phase transition](results/figures/laptop/e6_beyond.png)

## Is multiplying the errors worth it?

With the same small memory for everyone, on two trained circuits of 12 qubits, yes:

| Method | Ring, half-width | Certified | Varying, half-width | Certified |
|---|---|---|---|---|
| State compression only | <!--laptop|E8|ring, 12 qubits, 10 layers|methods|state_only|mean_half_width;.3f-->0.213<!----> | <!--laptop|E8|ring, 12 qubits, 10 layers|methods|state_only|certified;.0%-->91%<!----> | <!--laptop|E8|varying, 12 qubits, 6 layers|methods|state_only|mean_half_width;.3f-->0.389<!----> | <!--laptop|E8|varying, 12 qubits, 6 layers|methods|state_only|certified;.0%-->81%<!----> |
| Operator truncation only | <!--laptop|E8|ring, 12 qubits, 10 layers|methods|operator_only|mean_half_width;.3f-->9.559<!----> | <!--laptop|E8|ring, 12 qubits, 10 layers|methods|operator_only|certified;.0%-->0%<!----> | <!--laptop|E8|varying, 12 qubits, 6 layers|methods|operator_only|mean_half_width;.3f-->14.572<!----> | <!--laptop|E8|varying, 12 qubits, 6 layers|methods|operator_only|certified;.0%-->0%<!----> |
| Both, errors added | <!--laptop|E8|ring, 12 qubits, 10 layers|methods|meet_in_the_middle|mean_half_width;.3f-->0.064<!----> | <!--laptop|E8|ring, 12 qubits, 10 layers|methods|meet_in_the_middle|certified;.0%-->97%<!----> | <!--laptop|E8|varying, 12 qubits, 6 layers|methods|meet_in_the_middle|mean_half_width;.3f-->0.102<!----> | <!--laptop|E8|varying, 12 qubits, 6 layers|methods|meet_in_the_middle|certified;.0%-->91%<!----> |
| **Both, errors multiplied** | <!--laptop|E8|ring, 12 qubits, 10 layers|methods|product|mean_half_width;.3f-->0.012<!----> | <!--laptop|E8|ring, 12 qubits, 10 layers|methods|product|certified;.0%-->100%<!----> | <!--laptop|E8|varying, 12 qubits, 6 layers|methods|product|mean_half_width;.3f-->0.006<!----> | <!--laptop|E8|varying, 12 qubits, 6 layers|methods|product|certified;.0%-->100%<!----> |

That is <!--laptop|E8|ring, 12 qubits, 10 layers|times_tighter_than_one_end|estimate;.0f-->19<!----> and
<!--laptop|E8|varying, 12 qubits, 6 layers|times_tighter_than_one_end|estimate;.0f-->77<!----> times tighter than the better single method. But equal memory is a flattering
comparison. Let state compression use as much as it likes and it is exact at 12 qubits, and cheaper. So here is the
tightest interval each one reached, and what it cost (values above 1 say nothing, the observable is bounded by 1):

| Circuit | State compression only | Product |
|---|---|---|
| ring, 6 layers, 24 qubits | <!--laptop|E2|shapes|3|state_only|tightest_median;.2g-->9.2e-05<!----> in <!--laptop|E2|shapes|3|state_only|tightest_seconds;.3g-->6.85<!----> s | <!--laptop|E2|shapes|3|product|tightest_median;.2g-->3.8e-06<!----> in <!--laptop|E2|shapes|3|product|tightest_seconds;.3g-->1.64<!----> s |
| ring, 10 layers, 24 qubits | <!--laptop|E2|shapes|7|state_only|tightest_median;.2g-->0.039<!----> in <!--laptop|E2|shapes|7|state_only|tightest_seconds;.3g-->20<!----> s | <!--laptop|E2|shapes|7|product|tightest_median;.2g-->0.06<!----> in <!--laptop|E2|shapes|7|product|tightest_seconds;.3g-->24.8<!----> s |
| varying, 6 layers, 12 qubits | <!--laptop|E2|shapes|8|state_only|tightest_median;.2g-->1e-08<!----> in <!--laptop|E2|shapes|8|state_only|tightest_seconds;.3g-->0.1<!----> s | <!--laptop|E2|shapes|8|product|tightest_median;.2g-->1e-05<!----> in <!--laptop|E2|shapes|8|product|tightest_seconds;.3g-->3.04<!----> s |
| varying, 6 layers, 16 qubits | <!--laptop|E2|shapes|9|state_only|tightest_median;.2g-->0.71<!----> in <!--laptop|E2|shapes|9|state_only|tightest_seconds;.3g-->4.02<!----> s | <!--laptop|E2|shapes|9|product|tightest_median;.2g-->0.24<!----> in <!--laptop|E2|shapes|9|product|tightest_seconds;.3g-->19.6<!----> s |
| varying, 6 layers, 20 qubits | <!--laptop|E2|shapes|10|state_only|tightest_median;.2g-->9.9<!----> in <!--laptop|E2|shapes|10|state_only|tightest_seconds;.3g-->46.6<!----> s | <!--laptop|E2|shapes|10|product|tightest_median;.2g-->1.3<!----> in <!--laptop|E2|shapes|10|product|tightest_seconds;.3g-->25.6<!----> s |
| varying, 10 layers, 20 qubits | <!--laptop|E2|shapes|14|state_only|tightest_median;.2g-->20<!----> in <!--laptop|E2|shapes|14|state_only|tightest_seconds;.3g-->92.8<!----> s | <!--laptop|E2|shapes|14|product|tightest_median;.2g-->25<!----> in <!--laptop|E2|shapes|14|product|tightest_seconds;.3g-->0.07<!----> s |

The product wins clearly when the circuit is wide and shallow, loses when plain compression can be exact or the ring is
deep, and on deep circuits with long-range gates **both are useless**. I had predicted a clear win on the hard
circuits from 20 qubits up. Neither method reached a useful width there, so that prediction remains unproven.

![Half-width against CPU time for every method and size](results/figures/laptop/e2_methods.png)

## How fast does it get worse?

Exponentially, as far as I can see. With depth equal to width, the time to reach a half-width of 0.1 multiplies by about
e^<!--laptop|E4|fits|1|growth|exponential_rate|estimate;.2f-->0.72<!----> per qubit for trained ring models and
e^<!--laptop|E4|fits|5|growth|exponential_rate|estimate;.2f-->1.05<!----> for varying ones, and an exponential fits better than a
polynomial in all eight cases. Four or five sizes are few, so treat it as a direction and not a law.

My first version of this experiment said "polynomial" for five of the eight. The cause was embarrassing: the planner
polished a rough answer for 15 seconds when a larger, exact calculation would have taken one. It now stops polishing
once that costs more than moving up. Random ring circuits with 12 qubits became about ten times cheaper, and the
polynomials disappeared.

## Try it

Python 3.12 or newer, a Rust toolchain through `rustup`, and [uv](https://docs.astral.sh/uv/). No GPU.

```
make setup && make lint && make test && make smoke

uv run certified-circuits selfcheck                       # 200 random circuits against exact simulation
uv run certified-circuits sweep --experiment E8 --profile laptop
```

```python
from certified_circuits.certify import Budget, certify

result = certify(circuit, observable, budget=Budget(seconds=10))
result.label, result.interval, result.ledger
```

`make laptop` runs every experiment and resumes where it stopped. `make figures` redraws the plots and refills the
numbers in this file.

## Decisions I would defend

- **Soundness is separate from cleverness.** The planner may choose badly and cost time, but it has no way to make an
  interval wrong. Every bound is added up by code that does not know why a term was dropped.
- **The oracle shares nothing with the engine.** Exact values come from a separate state vector simulator in JAX, so one
  misunderstanding cannot hide in both.
- **Faults are planted on purpose.** The test suite breaks the accounting in known ways and fails if the checks stay
  quiet.
- **Floating point is treated as an error source.** Rounding has its own line in the ledger.

Pauli propagation, matrix product states, combining the two pictures and classical surrogates of quantum models are
established work by others. The exploratory part is turning the combination into a certificate per prediction, with the
product bound, and asking which trained models survive it. I make no claim to being first.

## Limits

- A certificate covers one model, one input and one size. It says nothing about how a family behaves as it grows.
- The bounds are pessimistic: the true error is typically <!--laptop|E2|median_slack;,.0f-->2,365<!----> times smaller than the proven one.
- Rounding is covered by a fixed allowance of 1e-8, not by interval arithmetic. The largest excess ever seen was
  <!--laptop|E1|largest_rounding;.0e-->1e-13<!---->. A purist would call the result a very careful computation and not a formal proof.
- Time budgets count modeled work, so that results do not depend on how busy the laptop is.
- A cheap classical imitation of a model agrees with it on only <!--laptop|E3|surrogate_agreement|estimate;.0%-->86%<!----> of inputs, so it does
  not replace the certificate.
- All models are noiseless and the tasks are small.

## Deviations from the specification

- The laptop profile uses depths 2, 6 and 10 and two seeds where the plan asked for more. The `extended` profile holds
  the full grid and has not been run.
- I added E8 (the two reference circuits on 32 inputs each), E9 (the kernel of the ZZ map), the narrowed ZZ map,
  and the planner rule described above.
- Memory peaked around 1.7 GB per worker at the top of the ladder. The target was 1.5 GB.

