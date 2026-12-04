import time
from dask.distributed import Client, LocalCluster


def slow_square(x):
    time.sleep(1)  # makes each task take time so you can see it in the dashboard
    return x * x


def run_demo(n_workers):
    with LocalCluster(n_workers=n_workers, threads_per_worker=1) as cluster, \
         Client(cluster) as client:
        print(f"Workers: {n_workers}")
        print(f"Dashboard: {client.dashboard_link}")
        input("Open the dashboard in your browser, then press Enter to start the tasks...")
        futures = [client.submit(slow_square, i) for i in range(40)]
        print(client.gather(futures))
        input("Done. Press Enter to close the cluster...")


if __name__ == "__main__":
    run_demo(4)