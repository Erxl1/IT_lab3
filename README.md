# Лабораторна робота № 3 — Варіант 7

Обробка зображень засобами Python, OpenCV та dlib.

## Завдання 1. Кадрування та виділення контурів

### Початкове зображення

![Початкове зображення](results/task1/00_original.png)

### Кадрування

#### 90 % ширини та висоти

![Кадрування 90 %](results/task1/01_crop_1.png)

#### 70 % ширини та висоти

![Кадрування 70 %](results/task1/01_crop_2.png)

#### 50 % ширини та висоти

![Кадрування 50 %](results/task1/01_crop_3.png)

### Область для подальшої обробки

![Вибрана область із підписом](results/task1/02_selected_crop.png)

![Вибрана область без підпису](results/task1/02_selected_crop_raw.png)

### Карти меж

#### Дослід 1 — Canny 30/90, ядро Гауса 5 × 5

![Карта меж: дослід 1](results/task1/03_edges_1.png)

#### Дослід 2 — Canny 60/150, ядро Гауса 5 × 5

![Карта меж: дослід 2](results/task1/03_edges_2.png)

#### Дослід 3 — Canny 100/220, ядро Гауса 5 × 5

![Карта меж: дослід 3](results/task1/03_edges_3.png)

#### Дослід 4 — Canny 60/150, без згладжування

![Карта меж: дослід 4](results/task1/03_edges_4.png)

#### Дослід 5 — Canny 60/150, ядро Гауса 9 × 9

![Карта меж: дослід 5](results/task1/03_edges_5.png)

### Контури на кольоровому зображенні

![Контури: дослід 1](results/task1/04_contours_1.png)

![Контури: дослід 2](results/task1/04_contours_2.png)

![Контури: дослід 3](results/task1/04_contours_3.png)

![Контури: дослід 4](results/task1/04_contours_4.png)

![Контури: дослід 5](results/task1/04_contours_5.png)

### Карти меж без підписів

![Карта меж без підпису: дослід 1](results/task1/03_edges_1_raw.png)

![Карта меж без підпису: дослід 2](results/task1/03_edges_2_raw.png)

![Карта меж без підпису: дослід 3](results/task1/03_edges_3_raw.png)

![Карта меж без підпису: дослід 4](results/task1/03_edges_4_raw.png)

![Карта меж без підпису: дослід 5](results/task1/03_edges_5_raw.png)

## Завдання 2. Визначення ключових точок обличчя

### Анфас

![Ключові точки обличчя: анфас](results/task2/01_frontal_landmarks.png)

### Поворот голови вбік

![Ключові точки обличчя: поворот](results/task2/02_side_left_landmarks.png)

### Нахил голови вниз і вбік

![Ключові точки обличчя: нахил](results/task2/03_side_right_landmarks.png)
