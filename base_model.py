from pathlib import Path
from keras.models import Sequential
from keras.layers import Flatten, Input, Rescaling, Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense, RandomRotation, RandomTranslation, RandomZoom


def base_model_experiment(input_shape=(224, 224, 3), filters_number=32, kernel_size=(3, 3), aug = False, pooling: str = 'gap', dense_layers: list = None, summary_path="base_model_summary.txt"):

    if aug:
        model = Sequential([
                Input(shape=input_shape),  # Warstwa wejściowa przyjmująca obrazy o rozmiarze 224x224 i 3 kanałach (RGB)
                RandomRotation(0.027, fill_mode='nearest'),  # Losowa rotacja obrazu w zakresie około ±10 stopni w celu zwiększenia różnorodności danych treningowych
                RandomTranslation(0.1, 0.1, fill_mode='nearest'),  # Losowe przesunięcie obrazu w poziomie i pionie o ±10% w celu zwiększenia różnorodności danych treningowych
                RandomZoom(0.1, 0.1, fill_mode='nearest'),  # Losowe powiększenie lub pomniejszenie obrazu o ±10% w celu zwiększenia różnorodności danych treningowych
                Rescaling(1./255),  # Normalizacja danych wejściowych do zakresu [0, 1]
            ])
    else:
        model = Sequential([
            Input(shape=input_shape),  # Warstwa wejściowa przyjmująca obrazy o rozmiarze 224x224 i 3 kanałach (RGB)
            Rescaling(1./255),  # Normalizacja danych wejściowych do zakresu [0, 1]
        ])

    for i in range(4):
        model.add(Conv2D(filters_number*(2**i), kernel_size, activation='relu')) # Warstwa konwulucyjna z filtrami i funkcją aktywacji ReLU
        model.add(MaxPooling2D((2, 2))) # Zmniejszenie dwukrotnie długości i szerokości mapy cech (obrazu)

    if pooling not in ['gap', 'flatten']:
        raise ValueError("Pooling must be either 'gap' or 'flatten'")

    if pooling == 'gap':
        model.add(GlobalAveragePooling2D()) # Zmniejszenie wymiarów mapy cech do jednowymiarowego wektora poprzez uśrednianie, aby ograniczyć liczbę parametrów i uniknąć przeuczenia

    if pooling == 'flatten':
        model.add(Flatten()) # Zmniejszenie wymiarów mapy cech do jednowymiarowego wektora poprzez spłaszczenie, aby ograniczyć liczbę parametrów i uniknąć przeuczenia

    if dense_layers:
        for item in dense_layers:
            if isinstance(item, (list, tuple)):
                for neuron_num in item:
                    model.add(Dense(neuron_num, activation='relu')) # Warstwa gęsta z funkcją aktywacji ReLU
            else:
                model.add(Dense(item, activation='relu')) # Warstwa gęsta z funkcją aktywacji ReLU

    model.add(Dense(10, activation='softmax')) # Warstwa wyjściowa z 10 neuronami (dla 10 klas) i funkcją aktywacji softmax do klasyfikacji wieloklasowej

    summary_file = Path(summary_path)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_file, "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda line: f.write(line + "\n")) # Zapisanie podsumowania architektury modelu do pliku .txt

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy']) # Kompilacja modelu z optymalizatorem Adam, funkcją straty dla klasyfikacji wieloklasowej i metryką dokładności

    return model
