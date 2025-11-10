import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional

class GradientDescent:

    def __init__(self, learning_rate: float = 0.01):
        self.learning_rate = learning_rate

    def y(self, x: float) -> float:
        """
        Исходная функция y(x) = x^3 * e^(ln^2 x)
        """
        if x <= 0:
            return float('inf')
        return x ** 3 * np.exp(np.log(x) ** 2)

    def dy(self, x: float) -> float:
        """
        Производная функции y(x) = x^3 * e^(ln^2 x)
        dy/dx = x^(2 + ln x) * (2 * ln x + 3)
        """
        if x <= 0:
            return float('inf')
        return x ** (2 + np.log(x)) * (2 * np.log(x) + 3)

    def get_min_with_gd(self, x0: float, num_steps: int,
                        threshold: float = 1e-6) -> List[float]:
        points = [x0]
        current_x = x0

        for step in range(num_steps):
            gradient = self.dy(current_x)
            new_x = current_x - self.learning_rate * gradient

            if abs(new_x - current_x) < threshold:
                break

            current_x = new_x
            points.append(current_x)

        return points

    def find_analytical_minimum(self, x_start: float = 0.1,
                                x_end: float = 2.0,
                                num_points: int = 1000) -> float:
        """
        Поиск реального минимума функции численными методамии
        """
        x_values = np.linspace(x_start, x_end, num_points)
        y_values = [self.y(x) for x in x_values]
        min_index = np.argmin(y_values)
        return x_values[min_index]

    def plot_optimization(self, points: List[float],
                          analytical_min: Optional[float] = None) -> None:
        """
        Построение графика функции и точек градиентного спуска
        """
        x_min, x_max = min(points) - 0.5, max(points) + 0.5
        x_plot = np.linspace(max(0.1, x_min), x_max, 1000)
        y_plot = [self.y(x) for x in x_plot]

        y_points = [self.y(x) for x in points]

        plt.figure(figsize=(12, 8))
        plt.plot(x_plot, y_plot, 'b-', linewidth=2,
                 label='y(x) = x³ * e^(ln²x)')
        plt.plot(points, y_points, 'ro-', linewidth=1, markersize=4,
                 label='Точки градиентного спуска')
        plt.plot(points[0], y_points[0], 'go', markersize=8,
                 label=f'Начальная точка: x={points[0]:.3f}')
        plt.plot(points[-1], y_points[-1], 'mo', markersize=8,
                 label=f'Конечная точка: x={points[-1]:.3f}')

        if analytical_min is not None:
            y_analytical = self.y(analytical_min)
            plt.plot(analytical_min, y_analytical, 'k*', markersize=12,
                     label=f'Реальный минимум: x={analytical_min:.3f}')

        plt.xlabel('x')
        plt.ylabel('y(x)')
        plt.title('Градиентный спуск для функции y(x) = x³ * e^(ln²x)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()