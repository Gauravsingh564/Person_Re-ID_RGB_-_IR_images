# ===== PRISM v2 - full pipeline: P1 setup -> P9 final evaluation, run as ONE Python process =====
# The parts share one namespace (exactly like running the notebook cells in order). On Kaggle the
# results were produced by concatenating the parts:  cat p1_setup.py ... p9_final_eval.py > run_all.py
# This runner executes the same files in the same order, which is equivalent.
#
#   cd /kaggle/working/prism2
#   nohup python -u run_all.py > log.txt 2>&1 &                      # first 30 epochs (fixed schedule)
#   PRISM_EPOCHS=50 nohup python -u run_all.py > log.txt 2>&1 &      # continue 30 -> 50 from the checkpoint
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = ['p1_setup.py', 'p2_data.py', 'p3a_modules.py', 'p3b_model.py', 'p4_losses_eval.py',
         'p5_build.py', 'p6_text_stage1.py', 'p7_train_epoch.py', 'p8_train.py', 'p9_final_eval.py']
for _part in PARTS:
    print(f'\n########## {_part} ##########', flush=True)
    exec(compile(open(os.path.join(HERE, _part)).read(), _part, 'exec'), globals())
