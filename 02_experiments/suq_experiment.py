import sys
from suqc import *
from suqc.utils.SeedManager.VadereSeedManager import VadereSeedManager

sys.path.append(os.path.abspath("output"))
sys.path.append(os.path.abspath(""))


def suq_experiment(path2model: str, path2scenario: str, path2output: str, output_folder: str, qoi:  str | list[str], param_var: List[Dict[str, Any]],
                   reps: int = 1, run_local: bool = True):

    jar_command = JarCommand(jar_file=path2model) \
        .add_option("-enableassertions") \
        .main_class("suq")

    param_var_seeds = VadereSeedManager(par_variations=param_var,
                                        rep_count=reps,
                                        vadere_fixed=False,
                                        is_seed_nested=False) \
        .get_new_seed_variation()
    print(param_var_seeds)

    setup = DictVariation(
        scenario_path=path2scenario,
        parameter_dict_list=param_var_seeds,
        qoi=qoi,
        model=jar_command,
        scenario_runs=1,
        post_changes=PostScenarioChangesBase(apply_default=True),
        output_path=path2output,
        output_folder=output_folder,
        remove_output=False,
    )
    if run_local:
        meta_info, data = setup.run(8)
    else:
        meta_info, data = setup.remote(-1)

    shutil.rmtree(os.path.join(path2output, output_folder, 'vadere_output'))

    return meta_info, data