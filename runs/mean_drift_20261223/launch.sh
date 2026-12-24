cd /shared/healthinfolab/phz24002/Zero-inflated-FM/runs/mean_drift_20261223
P=/shared/healthinfolab/phz24002/anaconda3/envs/zifm/bin/python
go(){ CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=2 setsid nohup $P -u drift.py ${@:3} > logs/$2.log 2>&1 < /dev/null & }
go 1 a 3:1042 0:42 0:1042 0:2042
go 1 b 1:42 1:1042 1:2042 3:42
go 2 c 2:42 2:1042 2:2042 3:2042
go 2 d 4:42 4:1042 4:2042
