from suq_experiment import suq_experiment

import os, sys
sys.path.append(os.path.abspath(""))
import time

if __name__ == "__main__":
    high_risk_threshold = 178.8
    scenario_name = "unstructuredQueue_dist"
    path2scenario = os.path.join("..", "experiment_data", "vadere", "scenarios", f"{scenario_name}.scenario")
    path2output = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    output_folder = os.path.splitext(os.path.basename(scenario_name))[0] + time.strftime("%Y%m%d-%H%M%S")
    path2model = os.path.join("..", "experiment_data", "vadere", "vadere-console.jar")
    path2empiricalData = os.path.join("..", "experiment_data", "empirical_data", "prep_survey_data.csv")

    njobs = 10
    reps = 50

    param_var = [
        {"instructionCognitionModelSourceParameters.[sourceId==3].adherenceProbability": 0.0,
         "instructionCognitionModelSourceParameters.[sourceId==5].adherenceProbability": 0.0
         },
        {"instructionCognitionModelSourceParameters.[sourceId==3].adherenceProbability": 0.0,
         "instructionCognitionModelSourceParameters.[sourceId==5].adherenceProbability": 1.0
         },
        {"instructionCognitionModelSourceParameters.[sourceId==3].adherenceProbability": 0.25,
         "instructionCognitionModelSourceParameters.[sourceId==5].adherenceProbability": 0.0
         },
        {"instructionCognitionModelSourceParameters.[sourceId==3].adherenceProbability": 0.25,
         "instructionCognitionModelSourceParameters.[sourceId==5].adherenceProbability": 1.0,
         },
        {"instructionCognitionModelSourceParameters.[sourceId==3].adherenceProbability": 0.5,
         "instructionCognitionModelSourceParameters.[sourceId==5].adherenceProbability": 0.0
         },
        {"instructionCognitionModelSourceParameters.[sourceId==3].adherenceProbability": 0.5,
         "instructionCognitionModelSourceParameters.[sourceId==5].adherenceProbability": 1.0
         },
        {"instructionCognitionModelSourceParameters.[sourceId==3].adherenceProbability": 0.75,
         "instructionCognitionModelSourceParameters.[sourceId==5].adherenceProbability": 0.0,
         },
        {"instructionCognitionModelSourceParameters.[sourceId==3].adherenceProbability": 0.75,
         "instructionCognitionModelSourceParameters.[sourceId==5].adherenceProbability": 1.0
         },
        {"instructionCognitionModelSourceParameters.[sourceId==3].adherenceProbability": 1.0,
         "instructionCognitionModelSourceParameters.[sourceId==5].adherenceProbability": 0.0
         },
        {"instructionCognitionModelSourceParameters.[sourceId==3].adherenceProbability": 1.0,
         "instructionCognitionModelSourceParameters.[sourceId==5].adherenceProbability": 1.0
         },
        {"instructionCognitionModelSourceParameters.[sourceId==3].adherenceProbability": 0.8346774193548387,
         "instructionCognitionModelSourceParameters.[sourceId==5].adherenceProbability": 0.0
         },
        {"instructionCognitionModelSourceParameters.[sourceId==3].adherenceProbability": 0.8346774193548387,
         "instructionCognitionModelSourceParameters.[sourceId==5].adherenceProbability": 1.0
         }
    ]
    qoi = ["pedestrianMaxDegreeOfExposure.txt"]

    run_local = True
    start = time.time()
    meta_info, data_df = suq_experiment(path2model, path2scenario, path2output, output_folder, qoi, param_var, reps,
                                     run_local)
    print("Total time: ", time.time() - start)
    data_df.to_csv(os.path.join(path2output, output_folder, "qoi_results.csv"))
