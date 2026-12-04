#!/bin/bash
set -e
set -x

chown -R "$(id -u):$(id -g)" "$HOME"

export OGGM_TEST_ENV="$1"
export OGGM_TEST_MODE=unset
export MPLBACKEND=agg

MPL_OUTPUT_OGGM_SUBDIR="$2"

if [[ $OGGM_TEST_ENV == *-* ]]; then
    export OGGM_TEST_MODE="${OGGM_TEST_ENV/*-/}"
    export OGGM_TEST_ENV="${OGGM_TEST_ENV/-*/}"
fi

[[ $OGGM_TEST_MODE == single ]] && export OGGM_TEST_MULTIPROC=False
[[ $OGGM_TEST_MODE == multi ]]  && export OGGM_TEST_MULTIPROC=True && export OGGM_MPL=--mpl
[[ $OGGM_TEST_MODE == mpl ]] && export OGGM_MPL=--mpl

if [[ $OGGM_TEST_ENV == minimal ]]; then
    # Special Mode for minimal tests on minimal Python-Image

    export PIP=pip3
    $PIP install --upgrade pytest git+https://github.com/OGGM/pytest-mpl.git
fi

[[ -d .git ]] || export SETUPTOOLS_SCM_PRETEND_VERSION="g$GITHUB_SHA"

$PIP install --upgrade coverage coveralls git+https://github.com/fmaussion/salem.git
$PIP install -e .
# worksteal needs pytest-xdist >= 3.2
$PIP install "pytest-xdist>=3.2"

export COVERAGE_RCFILE="$PWD/.coveragerc"

coverage erase

rc=0  # to separate logic failures from download outage
coverage run --source=./oggm --parallel-mode --module \
    pytest -n logical --dist worksteal --verbose --durations=0 --mpl-results-path="/tmp/oggm-mpl-results/${MPL_OUTPUT_OGGM_SUBDIR/:/_}/${OGGM_TEST_ENV/:/_}" $OGGM_MPL --run-slow --run-test-env $OGGM_TEST_ENV oggm || rc=$?
# 75: every failure was a download outage (this error code is defined in conftest)
[[ $rc == 75 ]] && echo "::error title=Infrastructure outage::all failures were caused by download outages. Please retry the tests later."
[[ $rc == 0 ]] || exit $rc

coverage combine
coverage xml
coverage report --skip-covered
