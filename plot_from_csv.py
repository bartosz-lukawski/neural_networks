import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from plots import plot_loss, plot_accuracy


def plot_from_csv(csv_path, output_png_path=None):
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Plik CSV nie istnieje: {csv_path}")

    # Jeśli nie podano nazwy wyjściowego pliku PNG, przyjmij taką samą nazwę jak plik CSV
    if output_png_path is None:
        output_png_path = csv_path.with_suffix('.png')
    else:
        output_png_path = Path(output_png_path)

    # Wczytanie danych z pliku CSV
    dane = pd.read_csv(csv_path)
    epoki = range(1, len(dane['loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Wykres strat treningowych i walidacyjnych
    plot_loss(ax1, epoki, dane)

    # Wykres dokładności treningowej i walidacyjnej
    plot_accuracy(ax2, epoki, dane)

    plt.tight_layout()
    plt.savefig(output_png_path)
    plt.close(fig)
    print(f"Zapisano wykres do: {output_png_path}")
    return output_png_path


if __name__ == "__main__":
    # Możliwość uruchomienia bezpośrednio z konsoli: python plot_from_csv.py [sciezka_do_csv] [sciezka_do_png]
    if len(sys.argv) > 1:
        csv_file = sys.argv[1]
        png_file = sys.argv[2] if len(sys.argv) > 2 else None
        plot_from_csv(csv_file, png_file)
    else:
        # Domyślnie szukamy najnowszego pliku CSV w katalogu logs
        base_dir = Path(__file__).resolve().parent
        logs_dir = base_dir / "logs"
        csv_files = sorted(logs_dir.glob("*.csv")) if logs_dir.exists() else []
        if csv_files:
            latest_csv = csv_files[-1]
            print(f"Wczytywanie najnowszego pliku: {latest_csv.name}")
            plot_from_csv(latest_csv)
        else:
            print("Nie znaleziono plików .csv w katalogu logs/")
