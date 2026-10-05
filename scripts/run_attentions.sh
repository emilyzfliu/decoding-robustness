export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}


# for ptb_type in 'char' 'token' 'shuffle' 'word' 'synonym' 'typo' 'adv'; do
#     python analysis/attentions.py --model 'gpt2' --ptb-type $ptb_type --ptb-pct 5 --out-root res_attentions_0820_debug --debug
#     python analysis/attentions.py --model 'gpt2' --ptb-type $ptb_type --ptb-pct 30 --out-root res_attentions_0820_debug --debug
# done


# after verified
for ptb_type in 'shuffle' 'token' ; do
    python analysis/attentions.py --model 'gpt2' --ptb-type $ptb_type --ptb-pct 5 --out-root redo_copying
    python analysis/attentions.py --model 'gpt2' --ptb-type $ptb_type --ptb-pct 30 --out-root redo_copying
done

