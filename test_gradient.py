import unittest
import numpy as np
from gradient import GradientDescent

class TestGradientDescent(unittest.TestCase):

    def setUp(self):
        self.gd = GradientDescent(learning_rate=0.01)

    def test_y_function(self):
        """Тест вычисления функции y(x)"""
        test_cases = [
            (1.0, 1.0),  # y(1) = 1^3 * e^(ln^2 1) = 1 * e^0 = 1
            (np.e, np.e ** 3 * np.e),  # y(e) = e^3 * e^(1) = e^4
        ]

        for x, expected in test_cases:
            with self.subTest(x=x):
                result = self.gd.y(x)
                self.assertAlmostEqual(result, expected, places=6)

    def test_dy_function(self):
        """Тест вычисления производной dy(x)"""
        min_point = self.gd.find_analytical_minimum()
        derivative_at_min = self.gd.dy(min_point)
        self.assertAlmostEqual(derivative_at_min, 0.0, places=2)

    def test_get_min_with_gd(self):
        """Тест градиентного спуска"""
        points = self.gd.get_min_with_gd(x0=1.5, num_steps=50, threshold=1e-6)

        # Проверяем, что список точек не пустой
        self.assertGreater(len(points), 0)

        # Проверяем, что начальная точка правильная
        self.assertEqual(points[0], 1.5)

        # Проверяем, что функция убывает (для выпуклой функции)
        y_values = [self.gd.y(x) for x in points]
        for i in range(1, len(y_values)):
            self.assertLessEqual(y_values[i], y_values[i - 1])

    def test_find_analytical_minimum(self):
        """Тест поиска аналитического минимума"""
        min_point = self.gd.find_analytical_minimum()

        self.assertGreater(min_point, 0.1)
        self.assertLess(min_point, 1.0)
        derivative = self.gd.dy(min_point)
        self.assertAlmostEqual(derivative, 0.0, places=2)

    def test_negative_input(self):
        """Тест обработки отрицательных входных данных"""
        # Для x <= 0 функция должна возвращать inf
        self.assertEqual(self.gd.y(-1), float('inf'))
        self.assertEqual(self.gd.dy(-1), float('inf'))
        self.assertEqual(self.gd.y(0), float('inf'))
        self.assertEqual(self.gd.dy(0), float('inf'))


if __name__ == "__main__":
    unittest.main()