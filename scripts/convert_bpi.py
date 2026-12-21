from pathlib import Path

from sleeper_impostor_llm.bpi import load_bpi_xes

XES_PATH = Path("data/raw/BPI_Challenge_2019.xes")

def main() -> None:
    df = load_bpi_xes(XES_PATH)
    print("shape:", df.shape)
    print("columns:")
    for col in df.columns:
        print(" ", col)
    out_path = Path("data/interim/bpi2019.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    print("saved:", out_path)



if __name__ == "__main__":
    main()