# Simulating the effects of communication and social influence on pathogen transmission in crowds
A simulation study that integrates psychological survey data into an agent-based
exposure model and explores how adherence to mask wearing and physical distancing
and factors associated with it (communication and social dynamics) influence
individual exposure risk in crowds.
Adherence values are directly sampled from the survey data and assigned to agents in
the simulation.
Crowd behaviour and infection dynamics are simulated
with [Vadere](https://gitlab.lrz.de/vadere/vadere). [Suq-control](https://gitlab.lrz.de/vadere/suq-controller)
is used to run multiple simulations in parallel, and [flowControl](https://github.com/roVer-HM/flowcontrol)
is used to integrate the sampled survey data into Vadere.


## Structure

- `01_survey_data_analysis/` — prepares the empirical survey data used to
  parameterize the simulations.
  - `prepare_sim_data.py` — selects and prepares the survey variables and writes
    `experiment_data/empirical_data/prep_survey_data.csv`, which all
    experiments read. Also produces descriptive figures in `output/`.
- `02_experiments/` — scripts that run the Vadere parameter studies via suqc.
  Results are written to `02_experiments/output/`.
- `03_results_analysis/` — analysis and plotting of the simulation results.
- `experiment_data/`
  - `vadere/scenarios/` — Vadere scenario files.
  - `vadere/*.jar` — Vadere builds (not tracked, see [Setup](#setup)).
  - `empirical_data/` — survey data (not tracked, see [Survey data](#survey-data)).
- `vadere/`, `suq-controller/`, `flowcontrol/` — git submodules.

## Survey data

The survey data is not part of this repository. It is available on OSF:
<https://osf.io/25yw4/files/4fyd2>.
Download it and save it in the folder experiment_data/empirical_data.

Then create the input file for the simulations:

```bash
cd 01_survey_data_analysis
python prepare_sim_data.py   # writes experiment_data/empirical_data/prep_survey_data.csv
```

## Setup

Requirements: Python 3.12, Java 17 (to run Vadere), and Maven (only to build Vadere).

Clone the repository including submodules:

```bash
git clone --recurse-submodules <repo-url>
cd covid_psychology_param_study
```

Install the Python dependencies (a virtual environment is recommended):

```bash
pip install -r requirements.txt
pip install -e suq-controller
```

The experiment scripts import `flowcontrol` and `suqc` from the submodules, so
both must be on the `PYTHONPATH` (`run_all.sh` sets this):

```bash
export PYTHONPATH="$PWD/flowcontrol:$PWD/suq-controller:$PWD:$PYTHONPATH"
```

The simulations require Vadere JARs in `experiment_data/vadere/`:

- `vadere-server.jar` — used by all experiments with survey-based adherence
  sampling (Vadere is controlled through flowControl via TraCI).
- `vadere-console.jar` — used by `unstructuredQueue_mask.py` and
  `unstructuredQueue_dist.py`.

Build them from the `vadere` submodule (see the build instructions on
[Vadere](https://gitlab.lrz.de/vadere/vadere)) and copy them into
`experiment_data/vadere/`.

## Running the experiments

`run_all.sh` runs the six main studies (about 29 h on 8 cores). Each script
runs 1000 repetitions per parameter combination with `njobs = 8` and uses the
ports 9999–10048 to talk to the Vadere servers.

| Script | Varied factors |
|---|---|
| `unstructuredQueue_mask_SSI_communication.py` | SSI with stewards × communication by stewards |
| `unstructuredQueue_mask_SSI_othersadhere.py` | SSI with the crowd × perceived adherence of others |
| `unstructuredQueue_dist_SSI_communication_inf{adh,notadh}.py` | as above, for physical distancing; infectious agent does / does not keep distance |
| `unstructuredQueue_dist_SSI_othersadhere_inf{adh,notadh}.py` | as above, for physical distancing |
| `unstructuredQueue_mask.py`, `unstructuredQueue_dist.py` | adherence probability only (no survey sampling) |

The quantity of interest is each agent's maximum degree of exposure
(`pedestrianMaxDegreeOfExposure.txt`). Each run folder contains
`qoi_results.csv` and `sample_data.csv` (the adherence values sampled for
each agent).

## Analysing the results

Output folders are named `<scenario><timestamp>`. You might need to rename the output paths in the following scripts. 

| Script | Figure |
|---|---|
| `03_results_analysis/analysis_communication_3plots.py` | mean share of highly exposed agents vs. communication, for mask wearing and distancing |
| `03_results_analysis/analysis_othersadhere_3plots.py` | same vs. perceived adherence of others |
| `03_results_analysis/analysis_*_single.py` | single-panel versions for mask wearing |
| `comparison_monte_carlo_distributions.py` | convergence check, 10² vs. 10³ runs |

## License

LGPL-3.0, see [LICENSE](LICENSE).
