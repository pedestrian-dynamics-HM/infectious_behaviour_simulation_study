#!/bin/bash

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT/flowcontrol:$PROJECT_ROOT:$PYTHONPATH"
export PYTHONPATH="$PROJECT_ROOT/suq-controller:$PROJECT_ROOT:$PYTHONPATH"

cd "$(dirname "$0")"

pipenv run python3 unstructuredQueue_dist_SSI_communication_infadh.py
pipenv run python3 unstructuredQueue_dist_SSI_communication_infnotadh.py
pipenv run python3 unstructuredQueue_dist_SSI_othersadhere_infadh.py
pipenv run python3 unstructuredQueue_dist_SSI_othersadhere_infnotadh.py
pipenv run python3 unstructuredQueue_mask_SSI_communication.py
pipenv run python3 unstructuredQueue_mask_SSI_othersadhere.py