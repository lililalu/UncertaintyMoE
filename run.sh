stage=$1
train_log_dir=$2
lr=$3
gpu=$4
ckpt=$5

# CUDA_VISIBLE_DEVICES=${gpu} 
line="
nohup python main.py 
--seed 888
--stage ${stage}
--module_model models.moe_research.w2v2_moe_fz24_aasist_stage
--tl_model models.tl_model_moe_stage
--data_module utils.loadData.asvspoof_data_DA
--savedir ${train_log_dir} 
--trained_model \"${ckpt}\"
--optim_lr ${lr}
--gpuid ${gpu} 
--batch_size 4
--epochs 50
--no_best_epochs 8
--optim adamw
--weight_decay 0.0001
--loss WCE
--beta 0.15
--stage2_ce_weight 0.1
--stage2_kl_weight 0.01
--stage3_edl_weight 0.1
--stage3_kl_weight 0.01
--kl_annealing_epochs 5
--balance_weight 0.00
--scheduler cosWarmup
--truncate 64600
--usingDA
> b_gpu_log/test_${gpu}.log
&"
# --usingDA
# --da_prob 0.7
echo ${line}
eval ${line}
