from gradient import GradientDescent

def main():
    gd = GradientDescent(learning_rate=0.01)

    # Параметры градиентного спуска
    x0 = 1.5  # Начальная точка
    num_steps = 200  # Количество шагов
    threshold = 1e-6  # Порог остановки

    print("Градиентный спуск для функции y(x) = x³ * e^(ln²x)")
    print(f"Начальная точка: x0 = {x0}")
    print(f"Количество шагов: {num_steps}")
    print(f"Скорость обучения: {gd.learning_rate}")
    print()

    derivative_at_x0 = gd.dy(x0)
    print(f"Производная в точке x0 = {x0}: {derivative_at_x0:.6f}")
    print()

    points = gd.get_min_with_gd(x0, num_steps, threshold)

    print("Результаты градиентного спуска:")
    print(f"Начальная точка: {points[0]:.6f}")
    print(f"Конечная точка: {points[-1]:.6f}")
    print(f"Количество выполненных шагов: {len(points)}")
    print(f"Значение функции в конечной точке: {gd.y(points[-1]):.6f}")
    print(f"Значение производной в конечной точке: {gd.dy(points[-1]):.6f}")
    print()

    analytical_min = gd.find_analytical_minimum()
    print(f"Реальный минимум функции: x = {analytical_min:.6f}")
    print(f"Значение функции в минимуме: {gd.y(analytical_min):.6f}")
    print()

    gd.plot_optimization(points, analytical_min)

if __name__ == "__main__":
    main()