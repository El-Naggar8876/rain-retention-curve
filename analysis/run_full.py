import subprocess, json, glob, time, os, threading, queue
D = '../out_all_100/daily_all.parquet'
def wait_g7():
    while subprocess.run(['pgrep', '-f', 'sensor 180 64 0 1 g7'], capture_output=True).stdout.strip(): time.sleep(20)
q = queue.Queue()
for f in [0, 1, 2, 3, 4]:
    for s in [1, 2, 3]: q.put(('sf', f, s))
def best_sensor():
    r = [x for g in glob.glob('res100/lstm/log_g[4-7].json') for x in json.load(open(g))]; b = min(r, key=lambda x: x['val_rmse']); json.dump(dict(grid=r, chosen=b), open('res100/lstm/grid_sensor.json', 'w'), indent=1); return b['L'], b['H']
def worker(i):
    if i == 1:
        wait_g7(); L, H = best_sensor()
        for f in [0, 1, 2, 3, 4]: subprocess.run(['python3', '14_lstm.py', 'res100', D, 'sensor', str(L), str(H), str(f), '1,2,3', f'full_sensor_f{f}'], stdout=open(f'lstm_full_w{i}.log', 'a'), stderr=subprocess.STDOUT)
    while True:
        try: v, f, s = q.get_nowait()
        except queue.Empty: return
        subprocess.run(['python3', '14_lstm.py', 'res100', D, v, '180', '64', str(f), str(s), f'full_{v}_f{f}_s{s}'], stdout=open(f'lstm_full_w{i}.log', 'a'), stderr=subprocess.STDOUT)
ts = [threading.Thread(target=worker, args=(i,)) for i in (0, 1)]; [t.start() for t in ts]; [t.join() for t in ts]; open('lstm_full_DONE', 'w').write('done')
