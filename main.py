from pathlib import Path
import re
from keras.callbacks import BackupAndRestore, ModelCheckpoint, CSVLogger
from data_loading import data_loading
from base_model import base_model_experiment
from plots import save_plots


def get_next_version(base_dir, model_name="base_model", config_name=None): # Sprawdzenie ostatniej wersji modelu w katalogach i wyznaczenie kolejnej wersji (np. v1, v2, v3...)
    prefix = rf"^{re.escape(model_name)}(?:_(?:summary|checkpoint|training_log|trained))?"
    if config_name:
        pattern = re.compile(rf"{prefix}_{re.escape(config_name)}_v(\d+)(?:\D|$)")
    else:
        pattern = re.compile(rf"{prefix}_v(\d+)(?:\D|$)")

    # Jeśli istnieje niedokończony backup (przerwane trenowanie), wznawiamy tę samą wersję
    backup_dir = base_dir / "backup_models"
    if backup_dir.exists():
        interrupted_versions = []
        for f in backup_dir.iterdir():
            if f.is_dir():
                match = pattern.search(f.name)
                if match:
                    interrupted_versions.append(int(match.group(1)))
        if interrupted_versions:
            return f"v{max(interrupted_versions)}"

    versions = [0]
    for d in [base_dir, base_dir / "models", base_dir / "logs"]:
        if d.exists():
            for f in d.iterdir():
                if f.is_file():
                    match = pattern.search(f.name)
                    if match:
                        versions.append(int(match.group(1)))
    return f"v{max(versions) + 1}"

print("Inicjalizacja zmiennych")

base_dir = Path(__file__).resolve().parent
directory = base_dir / "imgs" / "train"

# Automatyczne wyznaczenie kolejnej wersji (np. v1, v2, v3...)
version = get_next_version(base_dir, "base_model")
print(f"Wersja uruchomienia: {version}")

# Ustawienia hiperparametrów modelu
filters_number = 32 # Liczba filtrów w warstwach konwolucyjnych (na początku), co pozwala modelowi uczyć się różnych cech z obrazów
image_size = (224, 224) # Najpopularniejszy rozmiar wejściowy dla modeli CNN (np. ResNet, VGG, Inception)
batch_size = 64 # Optymalny rozmiar wsadu dla GPU i stabilnego oszacowania gradientu, jednocześnie mieszczący się w pamięci RAM/VRAM przy obrazach 224x224
kernel_size = (3, 3) # Najczęściej stosowany rozmiar jądra konwolucyjnego w CNN

train_ds, val_ds = data_loading(directory, image_size, batch_size)  # Wczytanie zbiorów treningowego i walidacyjnego

# Sprawdzenie wykrytych klas
print("Wykryte klasy:", train_ds.class_names)

# Do odpalenie na GPU, jeśli jest dostępne (równoległe ładowanie danych)
# train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE) # Prefetching danych w celu zwiększenia wydajności trenowania modelu poprzez równoległe ładowanie danych podczas trenowania. AUTOTUNE pozwala TensorFlow automatycznie dostosować rozmiar bufora do dostępnych zasobów systemowych.

# Do odpalenie, jeśli jest dostępne GPU i wystarczająca ilość pamięci RAM
# train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

# Do odpalenia na sprzęcie bez GPU i wykorzystując cache procesora
# train_ds = train_ds.cache()

# Na sprzęcie bez GPU i małą ilością RAM zostawić originalne train_ds

input_shape = (image_size[0], image_size[1], 3) # Kształt danych wejściowych (wysokość, szerokość, liczba kanałów)

# Sekcja do ręcznego ustawiania opcji modelu
base_model = base_model_experiment(input_shape, filters_number, kernel_size, aug=False, pooling='gap', dense_layers=None, summary_path=base_dir / "models" / f"base_model_summary_{version}.txt")

# Definicja wywołań zwrotnych (callbacks) do monitorowania procesu trenowania modelu
callbacks = [
    BackupAndRestore(backup_dir=base_dir / "backup_models" / f"base_model_{version}"), # Automatyczne tworzenie kopii zapasowej stanu trenowania modelu, aby można było wznowić trenowanie po przerwaniu
    ModelCheckpoint(filepath=base_dir / "models" / f"base_model_checkpoint_{version}.keras", save_best_only=True, monitor='val_loss', verbose=1), # Zapisywanie najlepszego modelu na podstawie minimalnej straty walidacyjnej
    CSVLogger(filename=base_dir / "logs" / f"base_model_training_log_{version}.csv", append=True) # Zapisywanie historii trenowania modelu do pliku CSV
]

base_model_trained = base_model.fit(train_ds, validation_data=val_ds, epochs=20, callbacks=callbacks) # Trenowanie modelu na zbiorze treningowym i walidacyjnym przez 20 epok

base_model.save(base_dir / "models" / f"base_model_trained_{version}.keras") # Zapisanie wytrenowanego modelu do pliku keras

# Tworzenie i zapisywanie wykresów
save_plots(base_model_trained, filename=f"base_model_{version}_results.png")

# Sekcja do automatycznego testowania ustawień modelu

# Lista słowników ze wszystkimi ustawieniami modelu do przetestowania
model_configs = [
    {"aug": True, "pooling": "gap", "dense_layers": None},
    {"aug": False, "pooling": "flatten", "dense_layers": None},
    {"aug": False, "pooling": "gap", "dense_layers": [64]},
    {"aug": False, "pooling": "gap", "dense_layers": [128, 64]},
    {"aug": False, "pooling": "gap", "dense_layers": [256, 128, 64]},
    {"aug": False, "pooling": "gap", "dense_layers": [512, 256, 128, 64]}
    
]

# Pętla po wszystkich ustawieniach modelu
for config in model_configs:
    aug = config["aug"]
    pooling = config["pooling"]
    dense_layers = config["dense_layers"]
    # Budowanie nazwy pliku tylko z ustawień różniących się od domyślnych
    parts = []
    if aug:
        parts.append("aug")
    if pooling != "gap":
        parts.append(pooling)
    if dense_layers:
        if isinstance(dense_layers, list):
            parts.append("dense_" + "-".join(str(x) for x in dense_layers))
        else:
            parts.append(f"dense_{dense_layers}")

    config_name = "_".join(parts)
    version = get_next_version(base_dir, "base_model", config_name=config_name)
    run_name = "_".join(parts + [version])

    # Tworzenie modelu z aktualnymi ustawieniami
    base_model = base_model_experiment(input_shape, filters_number, kernel_size, aug=aug, pooling=pooling, dense_layers=dense_layers, summary_path=base_dir / "models" / f"base_model_summary_{run_name}.txt")

    # Definicja wywołań zwrotnych (callbacks) do monitorowania procesu trenowania modelu
    callbacks = [
        BackupAndRestore(backup_dir=base_dir / "backup_models" / f"base_model_{run_name}"), # Automatyczne tworzenie kopii zapasowej stanu trenowania modelu, aby można było wznowić trenowanie po przerwaniu
        ModelCheckpoint(filepath=base_dir / "models" / f"base_model_checkpoint_{run_name}.keras", save_best_only=True, monitor='val_loss', verbose=1), # Zapisywanie najlepszego modelu na podstawie minimalnej straty walidacyjnej
        CSVLogger(filename=base_dir / "logs" / f"base_model_training_log_{run_name}.csv", append=True) # Zapisywanie historii trenowania modelu do pliku CSV
    ]

    base_model_trained = base_model.fit(train_ds, validation_data=val_ds, epochs=20, callbacks=callbacks) # Trenowanie modelu na zbiorze treningowym i walidacyjnym przez 20 epok

    base_model.save(base_dir / "models" / f"base_model_trained_{run_name}.keras") # Zapisanie wytrenowanego modelu do pliku keras

    # Tworzenie i zapisywanie wykresów
    save_plots(base_model_trained, filename=f"base_model_{run_name}_results.png")