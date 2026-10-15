import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    from plot_figures import plot_figures

    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data_submit"

    if args.recompute:
        from kicked_ising.regenerate import regenerate as calculate_kicked_ising
        from qca.regenerate import regenerate as calculate_qca
        from free_fermion.regenerate import regenerate as calculate_free_fermion

        data_dir = data_dir / "recomputed"
        calculate_kicked_ising(data_dir)
        calculate_qca(data_dir)
        calculate_free_fermion(data_dir)

    plot_figures(data_dir, root / "figures_submit")


if __name__ == "__main__":
    main()
