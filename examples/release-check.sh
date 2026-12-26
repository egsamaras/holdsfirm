#!/usr/bin/env bash
# Tests an agent, then checks the result against a release policy. It works in any CI system.
#
#   release-check.sh AGENT_URL POLICY RESULTS [BASELINE]
#
# RESULTS is a new folder, which gets the evidence and the report. BASELINE is an earlier run folder.
#
# It ends with 0 if every criterion was met, 1 if one wasn't, and 2 if the evidence can't decide.
# Treat 2 as a stop too: a release that couldn't be checked hasn't passed.
set -euo pipefail

agent=$1 policy=$2 results=$3 baseline=${4:-}

holdsfirm test-agent "$agent" --repeats 3 --output "$results"
holdsfirm gate "$results"/*/ --policy "$policy" ${baseline:+--baseline "$baseline"}
