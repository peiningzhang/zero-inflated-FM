cd /shared/healthinfolab/phz24002/Zero-inflated-FM/runs/baselines_20261223
export PYTHONNOUSERSITE=1 TABPFN_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_TELEMETRY=1 CUDA_VISIBLE_DEVICES=2 HF_HOME=$PWD/hf TABPFN_MODEL_CACHE_DIR=$PWD/tabpfn_weights
P=/shared/healthinfolab/phz24002/anaconda3/envs/zifm_baselines/bin/python
case $1 in
 tabpfn) OMP_NUM_THREADS=1 setsid nohup $P -u baselines.py tabpfn 1 0 1 2 3 4 > logs/tabpfn.log 2>&1 < /dev/null & ;;
 fast) OMP_NUM_THREADS=1 setsid nohup $P -u baselines.py tabpfn 1 0 1 2 3 4 > logs/tabpfn.log 2>&1 < /dev/null &
       OMP_NUM_THREADS=2 setsid nohup sh -c "$P -u baselines.py qrf 2 0 1 2 3 4 > logs/qrf.log 2>&1; $P -u baselines.py lgbq 2 0 1 2 3 4 > logs/lgbq.log 2>&1" > /dev/null 2>&1 < /dev/null & ;;
 tree) OMP_NUM_THREADS=$2 setsid nohup $P -u baselines.py treeffuser $2 $3 > "logs/treeffuser_${3%% *}.log" 2>&1 < /dev/null & ;;
esac
