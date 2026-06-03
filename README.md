# Geolokalizacja zdjęć typu Street View

Repozytorium zawiera kod do pracy magisterskiej dotyczącej przewidywania lokalizacji geograficznej na podstawie obrazów street-view. Problem jest modelowany jako klasyfikacja do komórek S2, które dyskretyzują powierzchnię ziemi, zamiast bezpośredniej regresji latitude/longitude.

## Cel pracy

Główne cele projektu:

1. Zbudowanie pipeline'u end-to-end do geolokalizacji obrazów.
2. Porównanie dwóch rodzin modeli: CNN (ResNet50) oraz Transformer (ViT).
3. Ocena jakości predykcji w metrykach klasyfikacyjnych (Top-1, Top-5) i geograficznych (błąd Haversine, dokładność w promieniu).
4. Analiza skalowalności modeli.

## Co jest w repozytorium

Projekt zawiera:

- kod do przygotowania metadanych i partycjonowania do komórek S2,
- kod treningowy dla wariantów ResNet i ViT,
- skrypty do benchmarków, ewaluacji i wizualizacji wyników,
- wytrenowane modele i wybrane artefakty wynikowe,
- wykresy, raporty CSV/JSON oraz dane pomocnicze do analizy.

## Czego NIE ma w repozytorium 

Ze względu na rozmiar nie wszystkie artefakty są dołączone:

1. Surowe zbiory danych obrazowych (katalog datasets, szczególnie pełne dane OSV5M) nie są częścią repozytorium.
2. Część dużych, interaktywnych map HTML (folium) nie jest dołączona do repozytorium.
3. Wytrenowane modele.

Co to oznacza praktycznie:

- aby odtworzyć pełny pipeline, musisz samodzielnie pobrać dane wejściowe i umieścić je w oczekiwanej strukturze katalogów,
- mapy HTML można wygenerować lokalnie po uruchomieniu skryptów predykcji/wizualizacji.

## Wymagania

- Python >= 3.10
- zależności z pliku requirements.txt

Instalacja:

```bash
pip install -r requirements.txt
```

Kluczowe biblioteki:

- tensorflow
- keras-hub + tensorflow-text (wariant ViT)
- pandas, numpy, scikit-learn
- folium, matplotlib, pillow
- s2sphere

## Architektura rozwiązania

Pipeline jest podzielony na moduły funkcjonalne:

1. Wejście danych
- ładowanie metadanych i mapowanie identyfikatorów obrazów do plików.

2. Przetwarzanie i podział
- podział train/val/test,
- adaptacyjne partycjonowanie geograficzne do komórek S2,
- budowa mapowania komórka -> indeks klasy.

3. Modelowanie
- ResNet50 jako zamrożony backbone + głowica klasyfikacyjna,
- ViT (keras-hub) jako alternatywa + głowica klasyfikacyjna.

4. Trenowanie
- callbacki: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger,

5. Ewaluacja i raportowanie
- metryki Top-1/Top-5,
- błąd geograficzny (Haversine),
- histogramy i podsumowania błędów,
- wizualizacje mapowe.

## Struktura katalogów (najważniejsze elementy)

```text
datasets/
   osv5m/
   osv5m_subset/
   selected_data/

models/
   finished_models/

outputs/
   evaluation_analysis/
   images_analysis/
   images_geo_analysis/
   s2_outputs/
   plots/
   predictions_*/

scripts/

src/
   processing/
   models/
   training/
   data_analysis/
   visualisation/
```

## Reprodukowalność

Aby wiernie odtworzyć eksperymenty:

1. Użyj tej samej wersji Pythona i bibliotek.
2. Zachowaj tę samą strukturę katalogów danych.
3. Pobierz dane.
4. Wygeneruj  partycjonowanie S2.
4. Uruchom trening oraz ewaluację tym samym zestawem parametrów i na takim samym środowisku.

## Autor

Autor - Jakub Jakubczak