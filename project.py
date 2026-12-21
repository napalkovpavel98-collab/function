import ast
import re
import warnings

import numpy as np
import plotly.graph_objects as go
import streamlit as st

# Границы отображения графика
X_MIN = -100
X_MAX = 100
Y_MIN = -100
Y_MAX = 100

# Шаг численного анализа
STEP = 0.01

FUNCTIONS = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "log": np.log,
    "exp": np.exp,
    "pi": np.pi,
    "e": np.e,
}

FUNCTION_NAMES = {"sin", "cos", "tan", "sqrt", "abs", "log", "exp"}
ALLOWED_NAMES = set(FUNCTIONS) | {"x"}

ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
)

def add_multiplication_signs(formula):
    """Добавляет знаки умножения в выражениях вроде 2x и 3(x + 1)."""
    formula = re.sub(
        r"(\d+(?:\.\d+)?|x|\))\s*(?=(?:x\b|pi\b|e\b|[a-zA-Z_]+\s*\())",
        r"\1*",
        formula,
    )
    formula = re.sub(r"\b(x|pi|e)\s*(?=\()", r"\1*", formula)
    formula = re.sub(r"\)\s*(?=\()", ")*", formula)
    formula = re.sub(r"\)\s*(?=\d)", ")*", formula)
    return formula

def validate_formula(formula):
    """Проверяет формулу и возвращает подготовленную для вычисления строку."""
    prepared = add_multiplication_signs(formula.strip())
    prepared = prepared.replace("^", "**")

    try:
        tree = ast.parse(prepared, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"Проверьте запись формулы: {error.msg}") from error

    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise ValueError("В формуле есть неподдерживаемая операция.")

        if isinstance(node, ast.Name) and node.id not in ALLOWED_NAMES:
            raise ValueError(f"Неизвестное имя: {node.id}")

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Можно использовать только разрешённые функции.")

            if node.func.id not in FUNCTION_NAMES:
                raise ValueError(
                    f"Функция {node.func.id} не разрешена."
                )

            if node.keywords:
                raise ValueError("Именованные аргументы функций не поддерживаются.")

    return prepared

def calculate(formula, x):
    """Вычисляет формулу для числа или массива x."""
    prepared = validate_formula(formula)
    allowed_names = {**FUNCTIONS, "x": x}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = eval(
            prepared,
            {"__builtins__": {}},
            allowed_names,
        )

    if np.isscalar(result):
        result = np.full_like(np.asarray(x, dtype=float), result, dtype=float)

    return np.asarray(result, dtype=float)

def get_function_type(formula):
    """Приблизительно определяет тип функции по её записи."""
    f = formula.replace(" ", "").lower()

    if re.fullmatch(
        r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)?(?:\*?x)?/x",
        f,
    ):
        return "обратная пропорциональность (гипербола)"

    if "x**2" in f:
        return "парабола (квадратичная)"

    if any(name + "(" in f for name in ("sin", "cos", "tan")):
        return "тригонометрическая"
    if "sqrt(" in f:
        return "с корнем"
    if "abs(" in f:
        return "с модулем"
    if "log(" in f:
        return "логарифмическая"
    if "exp(" in f:
        return "экспоненциальная"

    if "x" in f and "**" not in f:
        return "примерно линейная"

    return "другой тип"

def format_number(value):
    """Форматирует число для вывода."""
    if np.isclose(value, round(value), atol=1e-8):
        return str(int(round(value)))
    return f"{value:.3f}".rstrip("0").rstrip(".")

def intervals_from_mask(x, mask):
    """Объединяет соседние точки, удовлетворяющие маске, в интервалы."""
    indices = np.flatnonzero(mask)

    if len(indices) == 0:
        return []

    intervals = []
    start = previous = indices[0]

    for index in indices[1:]:
        if index == previous + 1:
            previous = index
        else:
            intervals.append((float(x[start]), float(x[previous])))
            start = previous = index

    intervals.append((float(x[start]), float(x[previous])))
    return intervals

def format_intervals(intervals):
    """Преобразует список интервалов в текст."""
    if not intervals:
        return "не обнаружены"

    return ", ".join(
        f"({format_number(left)}; {format_number(right)})"
        for left, right in intervals
    )

def get_properties(formula, left, right):
    """Численно оценивает свойства функции на заданном интервале."""
    x = np.arange(left, right + STEP / 2, STEP)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y = calculate(formula, x)

    valid = np.isfinite(y)
    valid_x = x[valid]
    valid_y = y[valid]

    if len(valid_x) == 0:
        raise ValueError(
            "На заданном интервале нет допустимых значений функции."
        )

    min_index = int(np.argmin(valid_y))
    max_index = int(np.argmax(valid_y))

    increasing = []
    decreasing = []

    if len(valid_y) >= 2:
        differences = np.diff(valid_y)

        increasing = intervals_from_mask(
            valid_x,
            np.append(differences > 1e-8, False),
        )
        decreasing = intervals_from_mask(
            valid_x,
            np.append(differences < -1e-8, False),
        )

    # Проверка чётности только на симметричной части интервала
    symmetric_limit = min(right, -left)
    parity = "не определена: интервал несимметричен относительно 0"

    if symmetric_limit > 0:
        test_x = np.arange(0, symmetric_limit + STEP / 2, STEP)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            positive_y = calculate(formula, test_x)
            negative_y = calculate(formula, -test_x)

        both_valid = np.isfinite(positive_y) & np.isfinite(negative_y)

        if np.any(both_valid):
            positive_y = positive_y[both_valid]
            negative_y = negative_y[both_valid]

            scale = max(
                1.0,
                float(np.max(np.abs(positive_y))),
                float(np.max(np.abs(negative_y))),
            )
            tolerance = 1e-3 * scale

            if np.max(np.abs(positive_y - negative_y)) < tolerance:
                parity = "чётная"
            elif np.max(np.abs(positive_y + negative_y)) < tolerance:
                parity = "нечётная"
            else:
                parity = "ни чётная, ни нечётная"

    asymptotes = None
    if get_function_type(formula) == "обратная пропорциональность (гипербола)":
        asymptotes = "вертикальная: x = 0"

    return {
        "domain": intervals_from_mask(x, valid),
        "range_min": float(np.min(valid_y)),
        "range_max": float(np.max(valid_y)),
        "parity": parity,
        "increasing": increasing,
        "decreasing": decreasing,
        "minimum": (
            float(valid_x[min_index]),
            float(valid_y[min_index]),
        ),
        "maximum": (
            float(valid_x[max_index]),
            float(valid_y[max_index]),
        ),
        "asymptotes": asymptotes,
    }

def find_intersections(pieces):
    """Приближённо ищет точки пересечения графиков."""
    points = []

    for i in range(len(pieces)):
        formula1, left1, right1 = pieces[i]

        for j in range(i + 1, len(pieces)):
            formula2, left2, right2 = pieces[j]

            start = max(left1, left2, X_MIN)
            end = min(right1, right2, X_MAX)

            if start >= end:
                continue

            x = np.arange(start, end + STEP / 2, STEP)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                y1 = calculate(formula1, x)
                y2 = calculate(formula2, x)

            difference = y1 - y2

            for k in range(len(x)):
                if not np.isfinite(difference[k]):
                    continue

                if np.isclose(difference[k], 0, atol=1e-8):
                    points.append((float(x[k]), float(y1[k])))

                elif (
                    k > 0
                    and np.isfinite(difference[k - 1])
                    and difference[k - 1] * difference[k] < 0
                ):
                    x_cross = x[k - 1] - difference[k - 1] * (
                        x[k] - x[k - 1]
                    ) / (difference[k] - difference[k - 1])

                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        y_cross = calculate(
                            formula1,
                            np.array([x_cross]),
                        )[0]

                    if np.isfinite(y_cross):
                        points.append((float(x_cross), float(y_cross)))

    unique_points = {}

    for px, py in points:
        unique_points[(round(px, 2), round(py, 2))] = (px, py)

    return list(unique_points.values())

# Интерфейс Streamlit
st.set_page_config(
    page_title="Графики функций",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Построение графиков функций")
st.write(
    "Введи формулы и интервалы, затем нажми "
    "«Построить графики»."
)

count = st.number_input(
    "Количество графиков",
    min_value=1,
    max_value=10,
    value=1,
    step=1,
)

st.caption(
    "Примеры: `2x + 1`, `x^2`, `sin(x)`, `1/x`. "
    "Функции: sin, cos, tan, sqrt, abs, log, exp; константы: pi, e. "
    "Тригонометрические функции принимают радианы."
)

formulas = []
intervals = []

for i in range(int(count)):
    st.subheader(f"График №{i + 1}")

    col_formula, col_left, col_right = st.columns([3, 1, 1])

    with col_formula:
        formula = st.text_input(
            "Формула y =",
            value="x" if i == 0 else "",
            placeholder="Например: sin(x), x^2, 2x + 1",
            key=f"formula_{i}",
        )

    with col_left:
        left = st.number_input(
            "От",
            value=float(X_MIN),
            key=f"left_{i}",
        )

    with col_right:
        right = st.number_input(
            "До",
            value=float(X_MAX),
            key=f"right_{i}",
        )

    formulas.append(formula)
    intervals.append((float(left), float(right)))

if st.button("Построить графики", type="primary"):
    try:
        pieces = []

        for i, (formula, (left, right)) in enumerate(
            zip(formulas, intervals),
            start=1,
        ):
            formula = formula.strip()

            if not formula:
                raise ValueError(f"Не введена формула для графика №{i}.")

            if left >= right:
                raise ValueError(
                    f"У графика №{i} левая граница должна быть меньше правой."
                )

            # Проверяем формулу до построения
            calculate(formula, np.array([0.0]))
            pieces.append((formula, left, right))

        fig = go.Figure()
        property_blocks = []

        for i, (formula, left, right) in enumerate(pieces, start=1):
            plot_left = max(left, X_MIN)
            plot_right = min(right, X_MAX)

            if plot_left < plot_right:
                x = np.arange(plot_left, plot_right + STEP / 2, STEP)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    y = calculate(formula, x)

                y[~np.isfinite(y)] = np.nan

                # Не соединяем ветви графика 1/x через разрыв около нуля
                if formula.replace(" ", "") == "1/x":
                    y[np.abs(x) < 0.05] = np.nan

                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=y,
                        mode="lines",
                        name=f"y = {formula}",
                        connectgaps=False,
                    )
                )

            properties = get_properties(formula, left, right)

            block = (
                f"**{i}) y = {formula}**\n\n"
                f"Тип функции: {get_function_type(formula)}\n\n"
                f"Область определения на интервале: "
                f"{format_intervals(properties['domain'])}\n\n"
                f"Область значений на сетке: "
                f"[{format_number(properties['range_min'])}; "
                f"{format_number(properties['range_max'])}]\n\n"
                f"Чётность: {properties['parity']}\n\n"
                f"Возрастает примерно на: "
                f"{format_intervals(properties['increasing'])}\n\n"
                f"Убывает примерно на: "
                f"{format_intervals(properties['decreasing'])}\n\n"
                f"Минимум на сетке (x; y): "
                f"({format_number(properties['minimum'][0])}; "
                f"{format_number(properties['minimum'][1])})\n\n"
                f"Максимум на сетке (x; y): "
                f"({format_number(properties['maximum'][0])}; "
                f"{format_number(properties['maximum'][1])})"
            )

            if properties["asymptotes"]:
                block += f"\n\nАсимптоты: {properties['asymptotes']}"

            property_blocks.append(block)

        intersections = find_intersections(pieces)

        if intersections:
            fig.add_trace(
                go.Scatter(
                    x=[point[0] for point in intersections],
                    y=[point[1] for point in intersections],
                    mode="markers",
                    name="Точки пересечения",
                    marker=dict(color="black", size=9),
                    hovertemplate=(
                        "x = %{x:.3f}<br>"
                        "y = %{y:.3f}"
                        "<extra></extra>"
                    ),
                )
            )

        fig.update_layout(
            title="Графики функций",
            xaxis_title="x",
            yaxis_title="y",
            height=650,
            hovermode="closest",
        )

        fig.update_xaxes(
            range=[X_MIN, X_MAX],
            showgrid=True,
            zeroline=True,
        )
        fig.update_yaxes(
            range=[Y_MIN, Y_MAX],
            showgrid=True,
            zeroline=True,
        )

        left_column, right_column = st.columns([2, 1])

        with left_column:
            st.plotly_chart(
                fig,
                use_container_width=True,
                config={"scrollZoom": True},
            )

        with right_column:
            st.subheader("Свойства функций")
            for block in property_blocks:
                st.markdown(block)
                st.divider()

        st.success(
            f"Построено графиков: {len(pieces)}. "
            f"Найдено точек пересечения: {len(intersections)}."
        )

        st.caption(
            "Свойства и точки пересечения вычисляются численно, "
            "поэтому результаты приблизительные."
        )

    except Exception as error:
        st.error(f"Не удалось построить графики: {error}")
