import subprocess
from pathlib import Path
from multiprocessing import Pool


DATASETS_DIR = Path("dataset")

# scripts to run IN ORDER
SCRIPTS = [
    "schema_linker",
    "intent_canonicalization",
    "querydsl_generation"
]


def run_pipeline(dataset_path: Path):
    global SCRIPTS
    for script in SCRIPTS:
        cmd = [
            "uv",
            "run",
            "-m",
            f"text_to_querydsl.{script}",
            "--dataset",
            str(dataset_path),
        ]

        print(f"[{dataset_path.name}] Running: {' '.join(cmd)}")

        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        if result.returncode != 0:
            print(
                f"[ERROR] Dataset {dataset_path.name}, script {script}.py failed")
            print(result.stderr)
            return  # stop pipeline for this dataset

    print(f"[DONE] Dataset {dataset_path.name}")


def main():
    dataset_entries = [
        d for d in DATASETS_DIR.iterdir()
        if d.is_dir()
    ]

    with Pool(processes=1) as pool:
        pool.map(run_pipeline, dataset_entries)


if __name__ == "__main__":
    main()
