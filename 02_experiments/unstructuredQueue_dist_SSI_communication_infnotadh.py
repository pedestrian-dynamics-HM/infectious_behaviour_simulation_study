import csv
import glob
import shutil

from flowcontrol.crownetcontrol.controller import Controller
from suqc import PostScenarioChangesBase, VadereControlDictVariation

import os, sys
sys.path.append(os.path.abspath(""))

import time
from flowcontrol.strategy.timestepping.timestepping import FixedTimeStepper
import numpy as np
import pandas as pd

stimulus_start_time = 20
infectious_adherence = 0.0
NR_BINS = 5
N_MIN = 30
DIRECT_NEIGHBOURS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
DIAGONAL_NEIGHBOURS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]

class AdherenceSampler(Controller):
    def __init__(self,
                 survey: pd.DataFrame):
        bins = np.linspace(0, 1, NR_BINS + 1)
        ssi_bin = pd.cut(survey["SSI_stewards"], bins=bins, labels=False, include_lowest=True)
        comm_bin = pd.cut(survey["communication_steward"], bins=bins, labels=False, include_lowest=True)
        self.cells = {(int(r), int(c)): grp["adherence_dist"].to_numpy()
                      for (r, c), grp in survey.groupby([ssi_bin, comm_bin])}
        self.adherence_pool = None
        self.rng = None
        self.seed = 0
        self.par_id = -1
        self.run_id = -1
        super().__init__(time_stepper=FixedTimeStepper(time_step_size=0.4, start_time=stimulus_start_time,
                                                       end_time=stimulus_start_time + 0))

    def pool_cell(self, ssi_bin, comm_bin):
        # Conditions only ever fall on the grid corners, so merging the direct
        # neighbours and then the diagonal ones (a single 3x3 block) is enough;
        # the general iterative neighbourhood pooling is unnecessary here.
        pool = [self.cells.get((ssi_bin, comm_bin), np.empty(0))]
        for neighbours in (DIRECT_NEIGHBOURS, DIAGONAL_NEIGHBOURS):
            if sum(a.size for a in pool) >= N_MIN:
                break
            pool += [self.cells.get((ssi_bin + dr, comm_bin + dc), np.empty(0))
                     for dr, dc in neighbours]
        return pd.Series(np.concatenate(pool))

    def init_empirical_df(self, param_var_row, par_id, run_id):
        self.par_id = par_id
        self.run_id = run_id
        self.seed = param_var_row.iloc[0]
        if self.rng is None:
            self.rng = np.random.RandomState(self.seed)

        self.effectiveness = param_var_row.iloc[2][0]["stimuli"][0]["effectiveness"]
        self.ssi = param_var_row.iloc[1][0]["sharedSocialIdentity"]

        bins = np.linspace(0, 1, NR_BINS + 1)
        ssi_bin = int(pd.cut([self.ssi], bins=bins, labels=False, include_lowest=True)[0])
        comm_bin = int(pd.cut([self.effectiveness], bins=bins, labels=False, include_lowest=True)[0])
        self.adherence_pool = self.pool_cell(ssi_bin, comm_bin)

    def handle_sim_step(self, sim_time, sim_state):

        ped_list =  self.con_manager.domains.v_person.get_id_list()
        per_run_path = os.path.join(
            path2output, output_folder, "samples", f"sample_{self.par_id}_{self.run_id}.csv"
        )
        os.makedirs(os.path.dirname(per_run_path), exist_ok=True)

        for ped_id in ped_list:
            if self.con_manager.domains.v_person.is_infectious(ped_id):
                pass
            else:
                random_nr = self.rng.randint(0, 1e6)
                adherence_probability = self.adherence_pool.sample(1, random_state=random_nr).values[0]
                self.con_manager.domains.v_person.set_adherence_probability(ped_id, str(adherence_probability))
                adherence_bin = self.con_manager.domains.v_person.is_adhering(ped_id)

                with open(per_run_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        [self.par_id, self.run_id, ped_id, self.effectiveness, self.ssi, adherence_probability, adherence_bin])

        self.time_stepper.forward_time()


if __name__ == "__main__":
    scenario_name = "unstructuredQueue_dist"

    path2scenario = os.path.join("..", "experiment_data", "vadere", "scenarios", f"{scenario_name}.scenario")
    path2output = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    output_folder = os.path.splitext(os.path.basename(scenario_name))[0] + time.strftime("%Y%m%d-%H%M%S")
    path2model = os.path.join("..", "experiment_data", "vadere","vadere-server.jar")
    path2empiricalData = os.path.join("..", "experiment_data", "empirical_data", "prep_survey_data.csv")

    njobs = 8
    reps = 1000

    param_var = [{"stimulusInfos": [{
                    "timeframe" : {
                    "startTime" : stimulus_start_time,
                    "endTime" : 10000.0
                    },
                    "stimuli": [{
                        "type": "DistancingInstruction",
                        "effectiveness": 0.0,
                        "socialDistance" : 1.5,
                        "cloggingTimeAllowedInSecs" : 20.0
                    }]
                }],
                "instructionCognitionModelSourceParameters" : [ {
                        "sourceId": 3,
                        "adherenceProbability": 0.0,
                        "sharedSocialIdentity": 0.0
                    }, {
                        "sourceId": 5,
                        "adherenceProbability": infectious_adherence
                    } ]
                },
                {"stimulusInfos": [{
                    "timeframe": {
                        "startTime": stimulus_start_time,
                        "endTime": 10000.0
                    },
                    "stimuli": [{
                        "type": "DistancingInstruction",
                        "effectiveness": 0.0,
                        "socialDistance" : 1.5,
                        "cloggingTimeAllowedInSecs" : 20.0
                    }]
                }],
                    "instructionCognitionModelSourceParameters": [{
                        "sourceId": 3,
                        "adherenceProbability": 0.0,
                        "sharedSocialIdentity": 1.0
                    }, {
                        "sourceId": 5,
                        "adherenceProbability": infectious_adherence
                    }]
                },{"stimulusInfos": [{
                    "timeframe" : {
                    "startTime" : stimulus_start_time,
                    "endTime" : 10000.0
                    },
                    "stimuli": [{
                        "type": "DistancingInstruction",
                        "effectiveness": 1.0,
                        "socialDistance" : 1.5,
                        "cloggingTimeAllowedInSecs" : 20.0
                    }]
                }],
                    "instructionCognitionModelSourceParameters" : [ {
                        "sourceId": 3,
                        "adherenceProbability": 0.0,
                        "sharedSocialIdentity": 0.0
                    }, {
                        "sourceId": 5,
                        "adherenceProbability": infectious_adherence
                    } ]
                },{"stimulusInfos": [{
                    "timeframe" : {
                    "startTime" : stimulus_start_time,
                    "endTime" : 10000.0
                    },
                    "stimuli": [{
                        "type": "DistancingInstruction",
                        "effectiveness": 1.0,
                        "socialDistance" : 1.5,
                        "cloggingTimeAllowedInSecs" : 20.0
                    }]
                }],
                    "instructionCognitionModelSourceParameters" : [ {
                        "sourceId": 3,
                        "adherenceProbability": 0.0,
                        "sharedSocialIdentity": 1.0
                    }, {
                        "sourceId": 5,
                        "adherenceProbability": infectious_adherence
                    } ]
                },
    ]
    qoi = ["pedestrianMaxDegreeOfExposure.txt"]

    survey_df = pd.read_csv(path2empiricalData)
    controller = AdherenceSampler(survey_df)

    start_time = time.time()
    setup = VadereControlDictVariation(
        scenario_path=path2scenario,
        parameter_dict_list=param_var,
        qoi=qoi,
        model_path=path2model,
        controller=controller,
        scenario_runs=reps,
        post_changes=PostScenarioChangesBase(apply_default=True),
        njobs_create_scenarios=1,
        output_path=path2output,
        output_folder=output_folder,
        remove_output=False,
        ports_avail=range(9999,10049)
    )

    par_var_df, data_df = setup.run(njobs)
    print(data_df)
    data_df.to_csv(os.path.join(path2output, output_folder, "qoi_results.csv"))

    sample_files = glob.glob(os.path.join(path2output, output_folder, "samples", "*.csv"))
    sample_df = pd.concat([pd.read_csv(f, header=None, names=[
        'par_id', 'run_id', 'pedestrianId', 'communication', 'SSI', 'adherenceProbability',
        'AdherenceBin']) for f in sample_files], ignore_index=True)
    sample_df.to_csv(os.path.join(path2output, output_folder, "sample_data.csv"), index=False)

    print("time [s]: ", time.time() - start_time)

    shutil.rmtree(os.path.join(path2output, output_folder, "vadere_output"))
    shutil.rmtree(os.path.join(path2output, output_folder, "samples"))