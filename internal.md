- Data Collection through teacher
```bash
python dextrah_lab/rl_games/play.py \
  --task=Dextrah-Kuka-Allegro \
  --checkpoint=pretrained_ckpts/teacher.pth \
  --record_mv_dir=mv_cape_dataset \
  --num_views=4 \
  --record_interval=10 \
  --yaw_left=-90 \
  --yaw_right=30
```

python play.py \
  --task=Dextrah-Kuka-Allegro \
  --headless \
  --num_envs=64 \
  --checkpoint=/home/anon/DEXTRAH/dextrah_lab/rl_games/logs/rl_games/dextrah_lstm/2026-04-24_22-21-32/nn/last_dextrah_lstm_ep_41800_rew_774.93774.pth \
  --record_mv_dir=mv_cape_dataset \
  --num_views=4 \
  --record_interval=10 \
  --yaw_left=-90 \
  --yaw_right=30 \
  --num_steps=1000
