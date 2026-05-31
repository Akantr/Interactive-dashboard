# Этап 1. Инициализация и загрузка данных
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
#_______________________________________________________________________
df_raw = None # Исходные данные
df_work = None # Рабочая копия
fig = plt.Figure(figsize=(9, 5.5), dpi=100)
canvas = None
current_chart = "line"
widgets = {} # кнопки для графиков
# ________________________Настройка шрифтов для кириллицы__________________
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False
# ── Загрузка и диагностика ──
df_raw = pd.read_csv('data_updated.csv')

# Этап 2. Предобработка и Feature Engineering
def preprocess_data():
  data = df_raw.copy() # Изолируйте изменения
  mask = ["load", "fare", "delay"]
  data[mask] = data[mask].replace(np.inf, np.nan)
  data=data.dropna(subset=mask).reset_index(drop=True)

  # ________________1. Фильтрация по условию варианта________________
  mask_load = (data["load"] < 0) | (data['load'] > 100)
  mask_delay = data["delay"] < 0
  u = np.nanmean(data['fare'])
  a = np.nanstd(data['fare'])
  mask_fare = (data['fare'] < u - 3*a) | (data['fare'] > u + 3*a)
  n_anomaly = (mask_load | mask_delay | mask_fare).sum() # количество аномальных строк

  #print(f"{n_anomaly} аномальных строк, это {n_anomaly/(n_rows/100)}% от общего количества строк")

  data['load'] = np.clip(data['load'], 0, 100)
  data['delay'] = np.where(data['delay'] < 0, 0, data['delay'])
  data['fare'] = np.clip(data['fare'], u - 3*a, u + 3*a)

  #___________________ 3. Обрезка выбросов (IQR по группам)______________
  air_id, air_group = np.unique(data['airline_id'], return_inverse=True)
  n_group = len(air_id) # количество групп
  group_low = np.zeros(n_group)
  group_up = np.zeros(n_group)
  all_replace = 0

  for i in range(n_group):
    mask = i == air_group
    group_val = (data['fare'][mask])

    q1 = np.nanpercentile(group_val, 25)
    q3 = np.nanpercentile(group_val, 75)
    group_median = np.nanmedian(group_val)
    group_low[i] = q1 - 1.5 * (q3 - q1)
    group_up[i] = q3 + 1.5 * (q3 - q1)

    out_mask = (group_val < group_low[i]) | (group_val > group_up[i])
    #print(f"В группе {i} количество выбросов: {out_mask.sum()}")
    all_replace += out_mask.sum()

    out_indices = np.where(mask)[0][out_mask]
    data.loc[mask, 'fare'] = group_median
  #print(f"Изменено {all_replace / (n_rows / 100)}%  строк")

  # _________________2. Безопасное вычисление производного признака_____
  data['price_per_flight'] = data['fare'] * data['load'] * 0.01 # цена за полет
  data['price_per_flight'] = np.nan_to_num(data['price_per_flight'], nan=0.0, posinf=0.0, neginf=0.0)

  #____________________ 4. Оптимизация категориальных полей_______________
  n_rows = len(data)
  group_id, air_group = np.unique(data['airline_id'], return_counts=True)
  rare_n = max(air_group) * 0.01
  rare_id = group_id[air_group < rare_n]
  rare_mask = np.isin(data['airline_id'], rare_id)
  data['airline_id'] = np.where(rare_mask, -1, data['airline_id'])

  data['booking_date'] = pd.to_datetime(data['booking_date'])

  return data

# Этап 3. Встраивание Figure в Tkinter
root = tk.Tk()
root.title(f"Дашборд: Вариант {30}")
root.geometry("1000x700")
root.configure(bg="#f0f2f5")

#___________________ Контейнер для графика__________________________
plot_frame = tk.Frame(root, bg="white", relief=tk.SUNKEN, bd=1)
plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

# ____________________Адаптер matplotlib -> Tkinter__________________
canvas = FigureCanvasTkAgg(fig, master=plot_frame)
canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

#_________________ Панель инструментов (зум, сохранение, сброс вида)_____
toolbar = NavigationToolbar2Tk(canvas, plot_frame)
toolbar.update()
toolbar.pack(side=tk.TOP, fill=tk.X)

#___________________ Контейнер для конпок графиков__________________________
ctrl_frame = tk.Frame(root)
ctrl_frame.pack(fill=tk.X, padx=10, pady=5)
dynamic_frame = tk.Frame(root)
dynamic_frame.pack(fill=tk.X, padx=10, pady=5)

# Этап 4, 6. Функции отрисовки графиков (библиотека seaborn)
def clear_figure():
  fig.clear() # Полная очистка осей перед новой отрисовкой

def plot_line():
#_________________Линейный график__________________ 
  global current_chart, df_work
  current_chart = "line"

  for widget in dynamic_frame.winfo_children():
        widget.destroy()

  # 1. Выбор авиакомпании (фильтр)
  tk.Label(dynamic_frame, text="Авиакомпания:").pack(side=tk.LEFT, padx=2)
  airlines = ["Все"] + sorted(df_work['airline_id'].unique())
  airline_var = tk.StringVar(value="Все")
  airline_combo = ttk.Combobox(dynamic_frame, textvariable=airline_var,
                                 values=airlines, width=10, state="readonly")
  airline_combo.pack(side=tk.LEFT, padx=5)

  # 2. Скользящее среднее (чекбокс + спинбокс)
  rolling_enabled = tk.BooleanVar(value=False)
  rolling_check = tk.Checkbutton(dynamic_frame, text="Скользящее среднее",
                                   variable=rolling_enabled)
  rolling_check.pack(side=tk.LEFT, padx=5)
  rolling_spin = tk.Spinbox(dynamic_frame, from_=0, to=500, width=5,
                              state='disabled')
  rolling_spin.pack(side=tk.LEFT)

  def toggle_rolling():
      rolling_spin.config(state='normal' if rolling_enabled.get() else 'disabled')
  rolling_check.config(command=toggle_rolling)

  # 3. Агрегация по периодам (день/неделя/месяц)
  tk.Label(dynamic_frame, text="Период:").pack(side=tk.LEFT, padx=2)
  period_var = tk.StringVar(value="Неделя")
  period_combo = ttk.Combobox(dynamic_frame, textvariable=period_var,
                                values=["День", "Неделя", "Месяц"], width=8,
                                state="readonly")
  period_combo.pack(side=tk.LEFT, padx=5)

  def apply_settings():
      # Получаем значения виджетов
      selected_airline = airline_var.get()
      do_rolling = rolling_enabled.get()
      window = int(rolling_spin.get()) if do_rolling else 0
      period = period_var.get()
      selected_label = labels_combo.get()

      data = df_work.copy()

      # Фильтр по авиакомпании
      if selected_airline != "Все":
        data = data.loc[data['airline_id'] == int(selected_airline)]

      # Агрегация по периодам (resample)
      if period != "День":
        data = data.set_index('booking_date')
        if period == "Неделя":
          data = data.resample('W').mean(numeric_only=True).reset_index()
        elif period == "Месяц":
          data = data.resample('ME').mean(numeric_only=True).reset_index()

      # Скользящее среднее
      if do_rolling and window > 0:
        data['load_rooling'] = data[selected_label].rolling(window=window,
                                                          min_periods=1).mean()
        y_col = 'load_rooling'
      else:
        y_col = selected_label

      # Отрисовка графика
      clear_figure()          
      ax = fig.add_subplot(111)
      sns.lineplot(data=data, x='booking_date', y=y_col, ax=ax)
      ax.set_title('Линейный график по дате')
      ax.set_xlabel('Дата')
      ax.set_ylabel(selected_label)
      fig.tight_layout()
      canvas.draw_idle() # Асинхронная перерисовка

  tk.Button(dynamic_frame, text="Применить", command=apply_settings).pack(side=tk.LEFT, padx=10)

  apply_settings()



def plot_bar():
#_________________Столбчатая диаграмма__________________
  global current_chart, df_work
  current_chart = "bar"

  for widget in dynamic_frame.winfo_children():
        widget.destroy()
  """
  # 1. Выбор авиакомпании (фильтр)
  tk.Label(dynamic_frame, text="Авиакомпания:").pack(side=tk.LEFT, padx=2)
  airlines = ["Все"] + sorted(df_work['airline_id'].unique())
  airline_var = tk.StringVar(value="Все")
  airline_combo = ttk.Combobox(dynamic_frame, textvariable=airline_var,
                                 values=airlines, width=10, state="readonly")
  airline_combo.pack(side=tk.LEFT, padx=5)
  """
  # 2. Смена типа агрегации (среднее / медиана / сумма)
  tk.Label(dynamic_frame, text="Агрегация:").pack(side=tk.LEFT, padx=2)
  agg_var = tk.StringVar(value="mean")
  agg_frame = tk.Frame(dynamic_frame)
  agg_frame.pack(side=tk.LEFT, padx=2)
  for text, val in [("Среднее", "mean"), ("Медиана", "median"), ("Сумма", "sum")]:
    tk.Radiobutton(agg_frame, text=text, variable=agg_var, value=val).pack(side=tk.LEFT)

  # 3. Биннинг (группировка цен)
  tk.Label(dynamic_frame, text="Группировка цен:").pack(side=tk.LEFT, padx=2)
  bin_var = tk.StringVar(value="Нет")
  bin_combo = ttk.Combobox(dynamic_frame, textvariable=bin_var,
                             values=["Нет", "Квартили"],
                             width=12, state="readonly")
  bin_combo.pack(side=tk.LEFT, padx=5)

  def apply_settings():
    # Получаем значения виджетов
    #selected_airline = airline_var.get()
    agg_method = agg_var.get()
    bin_mode = bin_var.get()
    selected_label = labels_combo.get()

    data = df_work.copy()

    # Биннинг
    if bin_mode != "Нет":
      data['fare_group'] = pd.cut(data[selected_label], bins=4, duplicates='drop', 
                                               labels=["1 кв.", "2 кв.", "3 кв.", "4 кв."])
      group_col = 'fare_group'
      xlabel = "Квартили"
    else:
      group_col = 'airline_id'
      xlabel = "Код авиакомпании"

    # Агрегация
    if agg_method == "mean":
      bar_data = data.groupby(group_col, as_index=False)[selected_label].mean()
    elif agg_method == "median":
      bar_data = data.groupby(group_col, as_index=False)[selected_label].median()
    else:  
      bar_data = data.groupby(group_col, as_index=False)[selected_label].sum()

    # Отрисовка столбчатой диаграммы 
    clear_figure()
    ax = fig.add_subplot(111)
    sns.barplot(data=bar_data, x=group_col, y=selected_label, ax=ax,
                    palette='viridis')
    ax.set_title("Столбчатая диаграмма по авиакомпаниям")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(selected_label)

    # Поворот названий, если это не квартили
    if len(bar_data) > 4:
      ax.tick_params(axis='x', rotation=90)

    fig.tight_layout()
    canvas.draw_idle()

  tk.Button(dynamic_frame, text="Применить", command=apply_settings).pack(side=tk.LEFT, padx=10)

  apply_settings()

def plot_scatter():
#_________________Точечная диаграмма__________________
  global current_chart, df_work
  current_chart = "scatter"

  for widget in dynamic_frame.winfo_children():
        widget.destroy()
  
  # 1. Выбор авиакомпании (фильтр)
  tk.Label(dynamic_frame, text="Авиакомпания:").pack(side=tk.LEFT, padx=2)
  airlines = ["Все"] + sorted(df_work['airline_id'].unique())
  airline_var = tk.StringVar(value="Все")
  airline_combo = ttk.Combobox(dynamic_frame, textvariable=airline_var,
                                 values=airlines, width=10, state="readonly")
  airline_combo.pack(side=tk.LEFT, padx=5)

  # 2. Количество данных
  tk.Label(dynamic_frame, text="Процент показанных данных:").pack(side=tk.LEFT, padx=2)
  percent_slider = tk.Scale(dynamic_frame, from_=0, to=100, orient=tk.HORIZONTAL, length=150)
  percent_slider.set(100)
  percent_slider.pack(side=tk.LEFT, padx=5)
  
  # 3. Еще один выбор поля
  tk.Label(dynamic_frame, text="Поле:").pack(side=tk.LEFT, padx=4)
  labels2 = df_work.copy().select_dtypes(include=[np.number]).columns
  label_var2 = tk.StringVar(value=labels2[0])
  labels_combo2 = ttk.Combobox(dynamic_frame, textvariable=label_var2,
                                values=list(labels2), width=10, state="readonly")
  labels_combo2.pack(side=tk.LEFT, padx=5)
  print("labels2:", labels2)
  def apply_settings():
      # Получаем значения виджетов
      selected_airline = airline_var.get()
      percent = percent_slider.get()  
      selected_label1 = labels_combo.get()
      selected_label2 = labels_combo2.get()

      data = df_work.copy().sample(frac=percent/100, random_state=39) 

      # Фильтр по авиакомпании
      if selected_airline != "Все":
        data = data.loc[data['airline_id'] == int(selected_airline)]

      clear_figure()
      ax = fig.add_subplot(111)
      sns.scatterplot(data=data, x=selected_label1, y=selected_label2, ax=ax)
      ax.set_title("Точечная диаграмма")
      ax.set_xlabel(selected_label1)
      ax.set_ylabel(selected_label2)

      fig.tight_layout()
      canvas.draw_idle()

  tk.Button(dynamic_frame, text="Применить", command=apply_settings).pack(side=tk.LEFT, padx=10)
  apply_settings()

def plot_heat_map():
#_________________Тепловая карта__________________
  global current_chart, df_work
  current_chart = "heat"

  for widget in dynamic_frame.winfo_children():
    widget.destroy()

  # 1. Выбор авиакомпании (фильтр)
  tk.Label(dynamic_frame, text="Авиакомпания:").pack(side=tk.LEFT, padx=2)
  airlines = ["Все"] + sorted(df_work['airline_id'].unique())
  airline_var = tk.StringVar(value="Все")
  airline_combo = ttk.Combobox(dynamic_frame, textvariable=airline_var,
                               values=airlines, width=10, state="readonly")
  airline_combo.pack(side=tk.LEFT, padx=5)

  # 2. Выбор типа тепловой карты (корреляция или сводная таблица по дням/часам)
  tk.Label(dynamic_frame, text="Тип:").pack(side=tk.LEFT, padx=2)
  matrix_type = tk.StringVar(value="Корреляция")
  type_combo = ttk.Combobox(dynamic_frame, textvariable=matrix_type,
                            values=["Корреляция", "Сводная таблица"], width=15,
                            state="readonly")
  type_combo.pack(side=tk.LEFT, padx=5)

  # 3. Еще один выбор поля
  tk.Label(dynamic_frame, text="Поле:").pack(side=tk.LEFT, padx=4)
  labels2 = df_work.copy().select_dtypes(include=[np.number]).columns
  label_var2 = tk.StringVar(value=labels2[0])
  labels_combo2 = ttk.Combobox(dynamic_frame, textvariable=label_var2,
                                values=list(labels2), width=10, state="readonly")
  labels_combo2.pack(side=tk.LEFT, padx=5)

  def apply_settings():
    # Получаем значения виджетов
    selected_airline = airline_var.get()
    mtype = matrix_type.get()
    selected_label = labels_combo.get()
    selected_label2 = labels_combo2.get()

    data = df_work.copy()

    # Фильтр по авиакомпании
    if selected_airline != "Все":
        data = data[data['airline_id'] == int(selected_airline)]

    if mtype == "Сводная таблица":
      # Извлекаем день недели (0=пн, 6=вс) 
      data['day_of_week'] = data['booking_date'].dt.dayofweek
      data['price_bin'] = pd.cut(data[selected_label2], bins=5, 
                           labels=['0-20%', '20-40%', '40-60%', '60-80%', '80-100%'])
      # Строим сводную таблицу
      pivot = data.pivot_table(index='day_of_week', columns='price_bin',
                                   values=selected_label, aggfunc='mean')

      clear_figure()
      ax = fig.add_subplot(111)
      sns.heatmap(pivot, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax,
            cbar_kws={'label': selected_label})
      ax.set_title("Тепловая карта")
      ax.set_xlabel(selected_label2)
      ax.set_ylabel("День недели")
    else:
      # Корреляционная матрица
      numeric_cols = data.select_dtypes(include=[np.number]).columns
      corr = data[numeric_cols].corr()
      clear_figure()
      ax = fig.add_subplot(111)
      sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=ax,
                      fmt='.2f', linewidths=0.5)
      ax.set_title("Корреляционная матрица")
    fig.tight_layout()
    canvas.draw_idle()

  tk.Button(dynamic_frame, text="Применить", command=apply_settings).pack(side=tk.LEFT, padx=10)
  
  # Первая отрисовка
  apply_settings()

# Этап 5. Панель управления и интерактивность
def refresh_data():
  global data
  data = preprocess_data()
  if current_chart == "line": plot_line()
  elif current_chart == "bar": plot_bar()
  elif current_chart == "scatter": plot_scatter()
  else: plot_heat_map()

def export_plot():
  filepath = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")])
  if filepath:
    fig.savefig(filepath, dpi=300, bbox_inches='tight')

# _____________________Панель кнопок_____________________
df_work = preprocess_data()

tk.Button(ctrl_frame, text="Линейный", command=plot_line, width=14).pack(side=tk.LEFT, padx=4)
tk.Button(ctrl_frame, text="Столбчатый", command=plot_bar, width=14).pack(side=tk.LEFT,
padx=4)
tk.Button(ctrl_frame, text="Точечный", command=plot_scatter, width=14).pack(side=tk.LEFT, padx=4)
tk.Button(ctrl_frame, text="Тепловой", command=plot_heat_map, width=14).pack(side=tk.LEFT, padx=4)

tk.Label(ctrl_frame, text="Поле:").pack(side=tk.LEFT, padx=4)
labels = df_work.copy().select_dtypes(include=[np.number]).columns
label_var = tk.StringVar(value=labels[0])
labels_combo = ttk.Combobox(ctrl_frame, textvariable=label_var,
                               values=list(labels), width=10, state="readonly")
labels_combo.pack(side=tk.LEFT, padx=5)

tk.Button(ctrl_frame, text=" Обновить", command=refresh_data, width=12).pack(side=tk.RIGHT,
padx=4)
tk.Button(ctrl_frame, text=" Экспорт", command=export_plot, width=12).pack(side=tk.RIGHT,
padx=4)

print(df_work.head(1))
print(type(df_work.head(1)))
print("labels:", labels)
plot_line()
root.mainloop()