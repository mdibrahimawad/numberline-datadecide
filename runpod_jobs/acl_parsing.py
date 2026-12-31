"""Run the frozen public diagnostic on a dedicated Linux GPU, without a cloud SDK."""
import argparse
import signal
from src.acl_validation.acquire import execute, run_pair, LIMITS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=LIMITS)
    parser.add_argument("--folder", default="frozen")
    parser.add_argument("--hourly", type=float, required=True)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--only", choices=["300M", "1B"])
    args = parser.parse_args()

    def worker(size, packed, digest, batch):
        if args.only:
            import torch
            device = {"300M": 0, "1B": 1}[size]
            torch.cuda.set_device(device)
            print(size, "using GPU", device, torch.cuda.get_device_name(device))
        # End this process on timeout. Billing for the pod itself continues.
        signal.alarm(LIMITS[args.stage])
        try:
            return run_pair(size, packed, digest, args.stage == "pilot", batch)
        finally:
            signal.alarm(0)

    execute(worker, **vars(args))


if __name__ == "__main__":
    main()
