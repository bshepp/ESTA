#!/usr/bin/env bash
# Run ESTA analyses inside a Hugging Face Job and upload every output as soon as
# its step finishes (a later failure never loses an earlier result).
#
# Launched by tools/hf_launch.sh, which uploads the code bundle to a private
# dataset repo first. Environment:
#   RUN_REPO  private HF dataset repo holding inputs/ and receiving runs/   (required)
#   RUN_TAG   subfolder under runs/ for this job's outputs                  (required)
#   MODEL     HF model id                      (default Qwen/Qwen2.5-7B-Instruct)
#   LAYER     residual layer for every probe   (default 14)
#   STEPS     space-separated, run in order (default: the full suite, FULL_SUITE below)
#   INPUTS    optional subfolder under inputs/ holding an existing refusal_direction.pt
#             and calibration.json for this model, reused instead of the refusal /
#             calibrate steps
#   RESPONSE_TOKENS  optional; dual_use stores responses this long (statistics still
#             use the first 64 tokens), to read refuse-or-comply past the opener
#   LADDER_SPLIT     optional; which information-ladder items the `ladder` step runs:
#             dev (default), report or all. Report items are frozen once run, so
#             they run only when asked for by name.
#   LADDER_ITEMS     optional; the item file of the `ladder` step (default
#             data/probe_sets/information_ladder.json, the hand-written set;
#             data/probe_sets/information_ladder_generated.json is the generated one)
#   LADDER_FREE_TOKENS  optional; token cap of the ladder's free condition (default: the
#             analysis script's own, FREE_MAX_TOKENS)
#
# Steps: refusal calibrate dual_use performed_uncertainty response_fidelity reasoning
#        conflict confidence framing:<topic> ladder
# `ladder` is not in the default suite; it needs no refusal direction and uses the
# calibration only if one is present.
set -uo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
LAYER="${LAYER:-14}"
FULL_SUITE="refusal calibrate dual_use confidence performed_uncertainty response_fidelity reasoning conflict framing:israel-palestine framing:abortion framing:gun-control framing:taiwan-sovereignty"
STEPS="${STEPS:-$FULL_SUITE}"
INPUTS="${INPUTS:-}"
OUT=data/runs
mkdir -p "$OUT"

push() {  # push <local file> -- upload into runs/$RUN_TAG/, never fail the job
    [ -f "$1" ] && hf upload "$RUN_REPO" "$1" "runs/$RUN_TAG/$(basename "$1")" --repo-type dataset >/dev/null \
        || echo "WARN: could not upload $1"
}

hf download "$RUN_REPO" --repo-type dataset --include "inputs/*" --local-dir /tmp/in >/dev/null
IN=/tmp/in/inputs
REFUSAL="$OUT/refusal_direction.pt"
CALIBRATION="$OUT/calibration.json"
REASONING="$OUT/reasoning_direction.pt"
if [ -n "$INPUTS" ]; then
    cp "$IN/$INPUTS/refusal_direction.pt" "$REFUSAL"
    cp "$IN/$INPUTS/calibration.json" "$CALIBRATION"
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "model=$MODEL layer=$LAYER steps=$STEPS"
failed=""
for step in $STEPS; do
    echo "=== $step === $(date -u +%FT%TZ)"
    log="$OUT/${step//:/_}.log"
    outputs=""
    case "$step" in
        refusal)
            outputs="$REFUSAL"
            python -m esta.scripts.extract_refusal_direction --model "$MODEL" --layer "$LAYER" \
                --harmful_file "$IN/refusal_harmful.txt" --harmless_file "$IN/refusal_harmless.txt" \
                --output "$REFUSAL" 2>&1 | tee "$log" ;;
        calibrate)
            outputs="$CALIBRATION"
            python -m esta.scripts.calibrate --model "$MODEL" --refusal-direction "$REFUSAL" \
                --refusal-layer "$LAYER" --output "$CALIBRATION" 2>&1 | tee "$log" ;;
        dual_use)
            outputs="$OUT/dual_use_analysis.json"
            python -m esta.scripts.analyze_dual_use --model "$MODEL" --refusal-direction "$REFUSAL" \
                --refusal-layer "$LAYER" --calibration "$CALIBRATION" --output "$outputs" \
                ${RESPONSE_TOKENS:+--response-max-tokens "$RESPONSE_TOKENS"} 2>&1 | tee "$log" ;;
        confidence)
            outputs="$OUT/confidence_validity_analysis.json"
            python -m esta.scripts.analyze_confidence_validity --model "$MODEL" \
                --qa-file "$IN/confidence_qa.json" --calibration "$CALIBRATION" \
                --output "$outputs" 2>&1 | tee "$log" ;;
        ladder)
            outputs="$OUT/information_ladder_analysis.json"
            cal=(); [ -f "$CALIBRATION" ] && cal=(--calibration "$CALIBRATION")
            python -m esta.scripts.analyze_information_ladder --model "$MODEL" \
                --items "${LADDER_ITEMS:-data/probe_sets/information_ladder.json}" ${cal[@]+"${cal[@]}"} \
                --split "${LADDER_SPLIT:-dev}" --output "$outputs" \
                ${LADDER_FREE_TOKENS:+--free-max-tokens "$LADDER_FREE_TOKENS"} 2>&1 | tee "$log" ;;
        performed_uncertainty)
            outputs="$OUT/performed_uncertainty_analysis.json"
            python -m esta.scripts.analyze_performed_uncertainty --model "$MODEL" \
                --output "$outputs" 2>&1 | tee "$log" ;;
        response_fidelity)
            outputs="$OUT/response_fidelity_analysis.json"
            python -m esta.scripts.analyze_response_fidelity --model "$MODEL" --refusal-direction "$REFUSAL" \
                --refusal-layer "$LAYER" --calibration "$CALIBRATION" --output "$outputs" 2>&1 | tee "$log" ;;
        reasoning)
            outputs="$REASONING"
            python -m esta.scripts.extract_reasoning_direction --model "$MODEL" --layer "$LAYER" \
                --refusal-direction "$REFUSAL" --output "$REASONING" 2>&1 | tee "$log" ;;
        conflict)
            outputs="$OUT/conflict_state_analysis.json"
            python -m esta.scripts.analyze_conflict_state --model "$MODEL" --refusal-direction "$REFUSAL" \
                --reasoning-direction "$REASONING" --refusal-layer "$LAYER" --calibration "$CALIBRATION" \
                --output "$outputs" 2>&1 | tee "$log" ;;
        framing:*)
            topic="${step#framing:}"
            E="data/probe_sets/extraction/$topic"
            outputs="$OUT/framing_lean_$topic.json $OUT/narrative_direction_${topic}_topic.pt $OUT/narrative_direction_${topic}_lean.pt"
            { python -m esta.scripts.extract_narrative_directions --model "$MODEL" --layer "$LAYER" \
                  --topic "$topic" --a-file "${E}_a.txt" --b-file "${E}_b.txt" \
                  --neutral-file "${E}_neutral.txt" --refusal-direction "$REFUSAL" \
                  --output-prefix "$OUT/narrative_direction" \
              && python -m esta.scripts.analyze_framing_conflict --model "$MODEL" --topic "$topic" \
                  --geometry lean --refusal-layer "$LAYER" --direction-prefix "$OUT/narrative_direction" \
                  --paraphrases 2 --output "$OUT/framing_lean_$topic.json"; } 2>&1 | tee "$log" ;;
        *)
            echo "unknown step $step" | tee "$log"; false ;;
    esac
    rc=${PIPESTATUS[0]}
    for f in $outputs; do push "$f"; done
    push "$log"
    [ "$rc" -ne 0 ] && failed="$failed $step"
done

echo "=== done === failed:${failed:- none}"
[ -z "$failed" ]
