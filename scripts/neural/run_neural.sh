#!/bin/bash
# Train and apply the neural baselines (run from the repository root; needs: pip install torch stanza).
# 1) split UzUDT-train: every 10th sentence -> dev (48 sentences), the rest -> train (435 sentences)
set -e
D=${GSU_DATA:-data}; O=outputs/neural; M=$O/models; mkdir -p $M
python3 - <<PY
b=open("$D/UD_Uzbek-UzUDT/uz_uzudt-ud-train.conllu",encoding="utf-8").read().strip().split("\n\n")
open("$O/uz_uzudt-train90.conllu","w",encoding="utf-8").write("\n\n".join(x for i,x in enumerate(b) if i%10!=9)+"\n\n")
open("$O/uz_uzudt-dev10.conllu","w",encoding="utf-8").write("\n\n".join(x for i,x in enumerate(b) if i%10==9)+"\n\n")
PY
UT=$D/UD_Uzbek-UT/uz_ut-ud-test.conllu; UZ=$D/UD_Uzbek-UzUDT/uz_uzudt-ud-test.conllu
# 2) Stanza lemmatizer, default hyperparameters, with and without UPOS, seeds 1-3
for cfg in pos nopos; do for s in 1 2 3; do
  name=stanza_${cfg}_s$s; extra=""; [ $cfg = nopos ] && extra="--no_pos"
  python3 -m stanza.models.lemmatizer --mode train --train_file $O/uz_uzudt-train90.conllu --eval_file $O/uz_uzudt-dev10.conllu \
     --output_file /tmp/dev_$name.conllu --shorthand uz_uzudt --save_dir $M --save_name $name.pt --seed $s --cpu $extra
  for t in ut uz; do f=$UT; [ $t = uz ] && f=$UZ
    python3 -m stanza.models.lemmatizer --mode predict --eval_file $f --output_file $O/pred_${name}_$t.conllu --shorthand uz_uzudt \
       --save_dir $M --save_name $name.pt --cpu $extra
  done
done; done
# 3) character-level Transformer (seed 1, with and without UPOS)
for cfg in pos nopos; do extra=""; [ $cfg = pos ] && extra="--pos"
  python3 scripts/neural/char_transformer.py --train $O/uz_uzudt-train90.conllu --dev $O/uz_uzudt-dev10.conllu --test $UT,$UZ \
     --out $O/ct_${cfg}_s1 --seed 1 --epochs 135 --patience 1000 --threads 2 --d 128 --layers 2 --ff 512 --batch 32 --const_lr --dropout 0.2 $extra
done
# 4) evaluation -> results/results_neural.json
python3 scripts/neural/eval_neural.py
