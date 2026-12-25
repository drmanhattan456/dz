import os
import re
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
import networkx as nx
import statsmodels.api as sm
from scipy.spatial import cKDTree
from shapely.geometry import box
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
from tqdm.auto import tqdm

# ДЗ 1-2
df = pd.read_excel('Петроградский_Прохоренков (1).xls').copy()
df['full_address'] = df['regaddressstreet'].astype(str).str.strip() + ", " + df['regaddresshouse'].astype(str).str.strip()

g_cols = [f'g{a}' for a in range(101)]
m_cols = [f'm{a}' for a in range(101)]
df['female_residents'] = df[g_cols].sum(axis=1)
df['male_residents'] = df[m_cols].sum(axis=1)
df['total_residents'] = df['female_residents'] + df['male_residents']
df = df.copy()
print('Всего жителей в исходной таблице:', df['total_residents'].sum())

ages = range(101)
age_freq = pd.DataFrame({
    'age': ages,
    'female': [df[f'g{age}'].sum() for age in ages],
    'male': [df[f'm{age}'].sum() for age in ages]
})
age_freq['total'] = age_freq['female'] + age_freq['male']
age_freq['rank'] = age_freq['total'].rank(ascending=False, method='first').astype(int)
age_rank = age_freq.sort_values('rank')

plt.figure(figsize=(10, 6))
plt.bar(ages, age_freq['total'], color='green')
plt.title("Распределение по возрастам", fontweight='bold')
plt.xlabel("возраст, лет", style='italic')
plt.ylabel('кол-во жителей', style='italic')
plt.grid(axis='y', linestyle='--')
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(age_rank['rank'], age_rank['total'], color='green')
plt.title('Ранговое распределение возрастов', fontweight='bold')
plt.xlabel('ранг', style='italic')
plt.ylabel('Число жителей', style='italic')
plt.grid(axis='both', linestyle=':')
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 10))
ax.barh(age_freq['age'], -age_freq['female'], color='pink', label='Женщины')
ax.barh(age_freq['age'], age_freq['male'], color='blue', label='Мужчины')
ax.xaxis.set_major_formatter(lambda x, pos: f'{abs(int(x))}')
ax.set_xlabel('Количество жителей', style='italic')
ax.set_ylabel('Возраст', style='italic')
ax.set_title('Половозрастная пирамида', fontweight='bold')
ax.legend(loc='lower right')
ax.grid(axis='both', linestyle='-.', linewidth=0.7)
plt.tight_layout()
plt.show()

age_groups = {'0-12': range(0, 13), '13-20': range(13, 21), '21-35': range(21, 36), '36-49': range(36, 50), '50-69': range(50, 70), '70-100': range(70, 101)}
labels = list(age_groups.keys())
group_cols = [f'grp_{name}' for name in labels]
den = df['total_residents'].replace(0, np.nan)

new_cols = {}
for name, grp_ages in age_groups.items():
    f_sub = df[[f'g{a}' for a in grp_ages]].sum(axis=1)
    m_sub = df[[f'm{a}' for a in grp_ages]].sum(axis=1)
    grp_sum = f_sub + m_sub
    new_cols[f'female_{name}'] = f_sub
    new_cols[f'male_{name}'] = m_sub
    new_cols[f'grp_{name}'] = grp_sum
    new_cols[f'share_{name}'] = (grp_sum / den * 100).round(2)

age_weights = np.arange(101)
total_by_age_house = df[g_cols].values + df[m_cols].values
new_cols['mean_age'] = np.where(df['total_residents'] > 0, (total_by_age_house @ age_weights) / df['total_residents'], np.nan)
df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
plt.figure(figsize=(10, 6))
valid_mean_age = df['mean_age'].dropna()
bins_5y = np.arange(0, 105, 5)
plt.hist(valid_mean_age, bins=bins_5y, color='blue', edgecolor='black', alpha=0.8)
plt.xticks(np.arange(0, 105, 10))
plt.title('Гистограмма распределения жилых домов по среднему возрасту жителей', fontweight='bold')
plt.xlabel('Средний возраст жителей в доме, лет', style='italic')
plt.ylabel('Количество домов', style='italic')
plt.grid(axis='y', linestyle='--')
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
plt.bar(labels, [df[col].sum() for col in group_cols], color='green')
plt.title("Частотное распределение по группам возрастов", fontweight='bold')
plt.xlabel("группа", style='italic')
plt.ylabel("кол-во чел.", style='italic')
plt.grid(axis='y', linestyle='--')
plt.tight_layout()
plt.show()

df_big = df[df['total_residents'] >= 100]
for name, color in [('0-12', 'blue'), ('13-20', 'red')]:
    top_children = df_big.sort_values(f'grp_{name}', ascending=False).head(10)
    top_share = df_big.sort_values(f'share_{name}', ascending=False).head(10)
    fig, axes = plt.subplots(2, 1, figsize=(10, 10))
    axes[0].barh(top_children['full_address'], top_children[f'grp_{name}'], color=color)
    axes[0].set_title(f'Топ-10 домов по числу жителей {name} лет', fontweight='bold')
    axes[0].grid(axis='x', linestyle='--')
    axes[1].barh(top_share['full_address'], top_share[f'share_{name}'], color=color)
    axes[1].set_title(f'Топ-10 домов по доле жителей {name} лет, %', fontweight='bold')
    axes[1].grid(axis='x', linestyle='--')
    fig.tight_layout(h_pad=3)
    plt.show()

# ДЗ 3
colors = ['red', 'blue', 'green', 'yellow', 'brown', 'grey']
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
for ax, name, color in zip(axes.flat, labels, colors):
    ax.scatter(df['total_residents'], df[f'grp_{name}'], color=color)
    ax.set_title(f'Население дома и жители {name} лет', fontdict={'fontweight': 'bold'}, loc='center')
    ax.set_xlabel('население дома', style='italic', loc='center')
    ax.set_ylabel(f'Жители {name} лет', style='italic', loc='center')
fig.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 10))
ax.scatter(df['total_residents'], df['male_residents'], color='blue', alpha=0.5, label='мужчины')
ax.scatter(df['total_residents'], df['female_residents'], color='pink', alpha=0.5, label='женщины')
ax.set_xlabel("Население дома", style='italic', loc='center')
ax.set_ylabel("количество представителей группы", style='italic', loc='center')
ax.set_title("Распределение половых групп", fontdict={'fontweight': 'bold'}, loc='center')
ax.legend(loc='best')
fig.tight_layout()
plt.show()

female_colors = ['#d9453d', '#e8883a', '#2e7d4f', '#d9453d', '#7b4fa3', '#e8883a']
male_colors = ['#3d6fd9', '#a0603a', '#4b3f9c', '#333333', '#4caf50', '#333333']
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
for ax, name, fc, mc in zip(axes.flat, labels, female_colors, male_colors):
    ax.scatter(df['total_residents'], df[f'female_{name}'], color=fc, alpha=0.4, label='женщины')
    ax.scatter(df['total_residents'], df[f'male_{name}'], color=mc, alpha=0.4, label='мужчины')
    ax.set_title(f'Население дома и жители {name} лет по полу', fontdict={'fontweight': 'bold'}, loc='center')
    ax.set_xlabel('население дома', style='italic', loc='center')
    ax.set_ylabel(f'Жители {name} лет', style='italic', loc='center')
    ax.legend(loc='best')
fig.tight_layout()
plt.show()

# ДЗ 4 
CACHE_FILE = 'geocoded_petrogradsky.csv'
df['geo_query'] = 'Россия, Санкт-Петербург, ' + df['regaddressstreet'].astype(str).str.strip().str.title() + ', ' + df['regaddresshouse'].astype(str).str.strip()

if os.path.exists(CACHE_FILE):
    cache = pd.read_csv(CACHE_FILE).rename(columns={'full_address': 'geo_query'})
else:
    cache = pd.DataFrame(columns=['geo_query', 'latitude', 'longitude', 'geocode_address'])

todo = sorted(set(df['geo_query']) - set(cache['geo_query']))
if todo:
    geolocator = Nominatim(user_agent='spb_petrogradsky_v1')
    geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1.1, max_retries=2, swallow_exceptions=True)
    new_rows = []
    for addr in tqdm(todo, desc='Nominatim'):
        loc = geocode(addr, timeout=10)
        new_rows.append({'geo_query': addr, 'latitude': loc.latitude if loc else None, 'longitude': loc.longitude if loc else None, 'geocode_address': loc.address if loc else None})
        if len(new_rows) % 100 == 0:
            pd.concat([cache, pd.DataFrame(new_rows)]).drop_duplicates('geo_query').to_csv(CACHE_FILE, index=False)
    cache = pd.concat([cache, pd.DataFrame(new_rows)]).drop_duplicates('geo_query')
    cache.to_csv(CACHE_FILE, index=False)

df = df.drop(columns=[c for c in ['latitude', 'longitude', 'geocode_address'] if c in df.columns]).merge(cache, on='geo_query', how='left')
df_clean = df.dropna(subset=['latitude', 'longitude']).reset_index(drop=True)
gdf = gpd.GeoDataFrame(df_clean, geometry=gpd.points_from_xy(df_clean['longitude'], df_clean['latitude']), crs='EPSG:4326')
gdf = gdf.cx[30.18:30.36, 59.94:60.00].reset_index(drop=True)
print(f'Домов в границах Петроградского района: {len(gdf)}, жителей в них: {gdf["total_residents"].sum()}')

gdf_m = gdf.to_crs(32636)
step = 500
xmin, ymin, xmax, ymax = gdf_m.total_bounds
cells = [box(x, y, x + step, y + step) for x in np.arange(xmin, xmax + step, step)[:-1] for y in np.arange(ymin, ymax + step, step)[:-1]]
grid = gpd.GeoDataFrame(geometry=cells, crs=gdf_m.crs)
joined = gpd.sjoin(gdf_m, grid, how='inner', predicate='within')
grid = grid.join(joined.groupby('index_right').agg(total=('total_residents', 'sum')))
fig, ax = plt.subplots(figsize=(10, 10))
grid.plot(column='total', cmap='Blues', legend=True, ax=ax, edgecolor='grey', linewidth=0.1, legend_kwds={'label': 'Население в клетке', 'shrink': 0.6})
gdf_m.plot(ax=ax, color='#d6336c', markersize=1.5, alpha=0.5)
ax.set_aspect('equal')
ax.set_title('Дома и плотность населения по сетке 500×500 м', fontweight='bold')
fig.tight_layout()
plt.show()

# ДЗ 5 
def corr_heatmap(data, method, title):
    corr = data.corr(method=method)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, cmap='coolwarm', vmin=-1, vmax=1, annot=True, fmt='.2f', square=True, cbar_kws={'shrink': 0.8}, ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    ax.set_title(title, fontweight='bold')
    fig.tight_layout()
    plt.show()
    return corr

MIN_HOUSES = 5
street = gdf_m.groupby('regaddressstreet').agg(houses=('full_address', 'count'), pop=('total_residents', 'sum'), **{f'grp_{n}': (f'grp_{n}', 'sum') for n in labels})
street = street[(street['houses'] >= MIN_HOUSES) & (street['pop'] > 0)].copy()
street['pop_per_house'] = street['pop'] / street['houses']
for n in labels:
    street[f'share_{n}'] = street[f'grp_{n}'] / street['pop'] * 100

names_corr = {'houses': 'дома', 'pop_per_house': 'жителей на дом', **{f'share_{n}': f'{n}, доля' for n in labels}}
data_corr = street[['houses', 'pop_per_house'] + [f'share_{n}' for n in labels]].rename(columns=names_corr)
corr_heatmap(data_corr, 'pearson', 'Матрица корреляций Пирсона (улицы)')
corr_heatmap(data_corr, 'spearman', 'Матрица корреляций Спирмена (улицы)')

# ДЗ 6
ev = pd.read_excel('События.xlsx')
ev['age'] = pd.to_numeric(ev['возраст'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')

def norm_street(s):
    s = str(s).lower().replace('ё', 'е')
    s = re.sub(r'\b(ул|улица|пр|пр-кт|проспект|наб|набережная|пер|переулок|аллея|пл|площадь|ш|шоссе|б-р|бульвар|дор|дорога|остров|о-в|линия|п|с)\b\.?', ' ', s)
    return ' '.join(sorted(re.findall(r'[а-яa-z0-9]+', s)))

def norm_house(h):
    s = str(h).lower().replace('ё', 'е').strip()
    s = re.sub(r'\.0$', '', s)
    m = re.match(r'^(\d+)', s)
    return m.group(1) if m else s

gdf_m['st_norm'] = gdf_m['regaddressstreet'].apply(norm_street)
gdf_m['hs_norm'] = gdf_m['regaddresshouse'].apply(norm_house)

ev_valid = ev[ev['улица'].notna() & (ev['улица'].astype(str).str.strip() != 'Не указана') & ev['номер дома'].notna()].copy()
ev_valid['st_norm'] = ev_valid['улица'].apply(norm_street)
ev_valid['hs_norm'] = ev_valid['номер дома'].apply(norm_house)

petr_districts = ['петроград', 'введенск', 'кронверк', 'петровск', 'аптекарск', 'чкаловск', 'посадск', 'n. 58', 'n. 59', 'n. 60', 'n. 61', 'n. 62', 'n. 63']
mask_petr = ev_valid['район'].astype(str).str.lower().apply(lambda x: any(k in x for k in petr_districts))
ev_petr = ev_valid[mask_petr].copy()

gdf_m = gdf_m.sort_values('total_residents', ascending=False).reset_index(drop=True)
ev_by_addr = ev_petr.groupby(['st_norm', 'hs_norm']).size().rename('events_count').reset_index()

gdf_m = gdf_m.merge(ev_by_addr, on=['st_norm', 'hs_norm'], how='left')
gdf_m['events_count'] = gdf_m['events_count'].fillna(0)
gdf_m.loc[gdf_m.duplicated(['st_norm', 'hs_norm']), 'events_count'] = 0
gdf_m['events_count'] = gdf_m['events_count'].astype(int)
print(f'Событий в Петроградском районе: {len(ev_petr)}, привязано к домам: {gdf_m["events_count"].sum()}')

# геолокация событий на карте 
fig, ax = plt.subplots(figsize=(10, 10))
gdf_m.plot(ax=ax, color='#cccccc', markersize=8, alpha=0.6, label='Жилые дома (без событий)')
ev_houses = gdf_m[gdf_m['events_count'] > 0]
ev_houses.plot(ax=ax, column='events_count', cmap='Reds', markersize=ev_houses['events_count'] * 60 + 40,
               edgecolor='black', linewidth=0.8, legend=True,
               legend_kwds={'label': 'Количество событий в доме', 'shrink': 0.6, 'ticks': sorted(ev_houses['events_count'].unique())})
ax.set_title('Геолокация событий в жилых домах Петроградского района', fontweight='bold')
ax.set_xlabel('Восточное смещение, м', style='italic')
ax.set_ylabel('Северное смещение, м', style='italic')
ax.set_aspect('equal')
fig.tight_layout()
plt.show()

# структура событий по социальным группам и возрасту
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
grp_counts = ev_petr['Социальная группа'].value_counts()
axes[0].barh([textwrap.fill(g, 25) for g in grp_counts.index], grp_counts.values, color='#2c4a8a')
axes[0].invert_yaxis()
axes[0].set_title('Распределение событий по социальным группам', fontweight='bold')
axes[0].set_xlabel('Количество событий', style='italic')
axes[0].grid(axis='x', linestyle='--')

axes[1].hist(ev_petr['age'].dropna(), bins=15, color='#a8323e', edgecolor='black', alpha=0.8)
axes[1].set_title('Возрастное распределение участников событий', fontweight='bold')
axes[1].set_xlabel('Возраст, лет', style='italic')
axes[1].set_ylabel('Количество событий', style='italic')
axes[1].grid(axis='y', linestyle='--')
fig.tight_layout()
plt.show()

groups = pd.get_dummies(ev['Социальная группа']).astype(float)
age_corr = pd.DataFrame([{'группа': g, 'Пирсон': ev['age'].corr(groups[g], method='pearson'), 'Спирмен': ev['age'].corr(groups[g], method='spearman')} for g in groups.columns]).set_index('группа')

pos = np.arange(len(age_corr))
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(pos - 0.2, age_corr['Пирсон'], height=0.4, color='#a8323e', label='Пирсон')
ax.barh(pos + 0.2, age_corr['Спирмен'], height=0.4, color='#2c4a8a', label='Спирмен')
ax.set_yticks(pos)
ax.set_yticklabels([textwrap.fill(g, 30) for g in age_corr.index])
ax.invert_yaxis()
ax.axvline(0, color='#333333', linewidth=0.8)
ax.set_title('Социальная группа и возраст', fontweight='bold')
ax.legend()
ax.grid(axis='x', linestyle='--')
fig.tight_layout()
plt.show()

# корреляция Спирмена между событиями и демографией жилых домов
house_corr_cols = ['events_count', 'total_residents', 'mean_age'] + [f'share_{n}' for n in labels]
house_corr_names = {'events_count': 'число событий', 'total_residents': 'население дома', 'mean_age': 'средний возраст', **{f'share_{n}': f'доля {n}' for n in labels}}
corr_heatmap(gdf_m[house_corr_cols].rename(columns=house_corr_names), 'spearman', 'Корреляция Спирмена: события и демография домов')

# граф
RADIUS = 100
coords = np.column_stack([gdf_m.geometry.x, gdf_m.geometry.y])
pairs = cKDTree(coords).query_pairs(r=RADIUS)

G = nx.Graph()
G.add_nodes_from(range(len(gdf_m)))
G.add_edges_from(pairs)

degrees = [d for _, d in G.degree()]
print(f'Граф домов (порог {RADIUS} м): вершин={G.number_of_nodes()}, рёбер={G.number_of_edges()}, '
      f'плотность={nx.density(G):.4f}, средняя степень={np.mean(degrees):.2f}, '
      f'компонент связности={nx.number_connected_components(G)}')

fig, ax = plt.subplots(figsize=(10, 10))
for u, v in G.edges():
    ax.plot([coords[u, 0], coords[v, 0]], [coords[u, 1], coords[v, 1]], color='#666666', alpha=0.18, linewidth=0.5, zorder=1)
no_ev = gdf_m[gdf_m['events_count'] == 0]
has_ev = gdf_m[gdf_m['events_count'] > 0]
no_ev.plot(ax=ax, color='#3b7ea1', markersize=6, alpha=0.5, label='Дома без событий', zorder=2)
has_ev.plot(ax=ax, column='events_count', cmap='YlOrRd', markersize=has_ev['events_count'] * 35 + 25, edgecolor='black', linewidth=0.5, legend=True, legend_kwds={'label': 'Число событий в доме', 'shrink': 0.6}, zorder=3)
ax.set_title(f'Пространственный граф домов (порог {RADIUS} м) и события', fontweight='bold')
ax.set_aspect('equal')
fig.tight_layout()
plt.show()

gdf_m['degree'] = degrees
gdf_m['neighbor_mean_pop'] = [gdf_m.iloc[list(G.neighbors(n))]['total_residents'].mean() if G.degree(n) > 0 else 0 for n in G.nodes()]
gdf_m['neighbor_mean_events'] = [gdf_m.iloc[list(G.neighbors(n))]['events_count'].mean() if G.degree(n) > 0 else 0 for n in G.nodes()]

net_cols = ['events_count', 'total_residents', 'degree', 'neighbor_mean_pop', 'neighbor_mean_events']
net_names = {'events_count': 'события в доме', 'total_residents': 'жители дома', 'degree': 'число соседей', 'neighbor_mean_pop': 'население соседей', 'neighbor_mean_events': 'события у соседей'}
corr_heatmap(gdf_m[net_cols].rename(columns=net_names), 'spearman', 'Сетевой анализ: корреляция Спирмена с учётом соседей')

#регрессия
gdf_m['log_pop'] = np.log1p(gdf_m['total_residents'])
reg_features = ['log_pop', 'share_0-12', 'share_13-20', 'share_21-35', 'share_50-69', 'share_70-100', 'neighbor_mean_events']
reg_df = gdf_m[['events_count'] + reg_features].fillna(0).copy()

X = sm.add_constant(reg_df[reg_features])
y = reg_df['events_count']

ols_model = sm.OLS(y, X).fit()
poisson_model = sm.GLM(y, X, family=sm.families.Poisson()).fit()
print(ols_model.summary())

reg_df['pred_ols'] = np.maximum(0, ols_model.predict(X))
reg_df['pred_poisson'] = poisson_model.predict(X)
rmse_ols = np.sqrt(np.mean((y - reg_df['pred_ols']) ** 2))
rmse_pois = np.sqrt(np.mean((y - reg_df['pred_poisson']) ** 2))
print(f'OLS: R2 = {ols_model.rsquared:.3f}, RMSE = {rmse_ols:.3f} | Poisson: Pseudo-R2 = {1 - poisson_model.deviance / poisson_model.null_deviance:.3f}, RMSE = {rmse_pois:.3f}')

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(y, reg_df['pred_ols'], alpha=0.45, color='#2c4a8a', label='OLS (линейная)')
ax.scatter(y, reg_df['pred_poisson'], alpha=0.45, color='#d95f02', marker='^', label='GLM (Пуассон)')
max_val = max(y.max(), reg_df['pred_ols'].max(), reg_df['pred_poisson'].max())
ax.plot([0, max_val], [0, max_val], 'r--', label='Идеальный прогноз')
ax.set_title('Сравнение регрессионных моделей: Факт vs Прогноз', fontweight='bold')
ax.set_xlabel('Фактическое число событий в доме', style='italic')
ax.set_ylabel('Предсказанное число событий', style='italic')
ax.legend()
ax.grid(linestyle='--')
fig.tight_layout()
plt.show()


# прогноз населения
raw_spb = pd.read_excel('Возрастно_половая_структура_населения.xls', header=None)
year_row_idx = raw_spb[raw_spb.apply(lambda r: r.astype(str).str.contains('2013').any(), axis=1)].index[0]
gender_row = raw_spb.iloc[year_row_idx + 1]

year_cols = {}
cur_yr = None
for c in range(raw_spb.shape[1]):
    val = str(raw_spb.iloc[year_row_idx, c]).strip()
    m_yr = re.search(r'(20\d{2})', val)
    if m_yr:
        cur_yr = int(m_yr.group(1))
        year_cols[cur_yr] = {}
    if cur_yr is not None:
        g_val = str(gender_row.iloc[c]).lower()
        if 'муж' in g_val:
            year_cols[cur_yr]['m'] = c
        elif 'жен' in g_val:
            year_cols[cur_yr]['f'] = c

years_list = sorted([yr for yr, d in year_cols.items() if 'm' in d and 'f' in d])
print('Годы в файле структуры населения:', years_list)

age_rows = raw_spb.iloc[year_row_idx + 2:].copy()
age_rows = age_rows[age_rows[0].astype(str).str.contains('до 1 года|от ', case=False, na=False)].head(101)

df_spb_m = pd.DataFrame({yr: pd.to_numeric(age_rows[year_cols[yr]['m']], errors='coerce').fillna(0).values for yr in years_list})
df_spb_f = pd.DataFrame({yr: pd.to_numeric(age_rows[year_cols[yr]['f']], errors='coerce').fillna(0).values for yr in years_list})

# коэф. дожития
surv_m_list = []
surv_f_list = []
for yr in years_list[:-1]:
    sm_yr = np.clip(df_spb_m[yr + 1].values[1:] / np.maximum(df_spb_m[yr].values[:-1], 1), 0.5, 1.05)
    sf_yr = np.clip(df_spb_f[yr + 1].values[1:] / np.maximum(df_spb_f[yr].values[:-1], 1), 0.5, 1.05)
    surv_m_list.append(sm_yr)
    surv_f_list.append(sf_yr)

surv_m = np.mean(surv_m_list, axis=0)
surv_f = np.mean(surv_f_list, axis=0)
if len(surv_m) < 100:
    surv_m = np.pad(surv_m, (0, 100 - len(surv_m)), mode='edge')
    surv_f = np.pad(surv_f, (0, 100 - len(surv_f)), mode='edge')

plt.figure(figsize=(10, 5))
plt.plot(range(len(surv_m)), surv_m, label='Мужчины', color='blue')
plt.plot(range(len(surv_f)), surv_f, label='Женщины', color='#d6336c', linewidth=2)
plt.axhline(1.0, color='grey', linestyle=':')
plt.title(f'Коэффициенты дожития {years_list[0]}–{years_list[-1]} гг.', fontweight='bold')
plt.xlabel('Возраст, лет', style='italic')
plt.ylabel('Коэффициент перехода в следующий возраст', style='italic')
plt.legend()
plt.grid(linestyle='--')
plt.tight_layout()
plt.show()

# прогноз рожд.
births_hist = np.array([df_spb_m[yr].iloc[0] + df_spb_f[yr].iloc[0] for yr in years_list])
women_reprod_hist = np.array([df_spb_f[yr].iloc[15:50].sum() for yr in years_list])
cbr_hist = births_hist / women_reprod_hist

X_yr = sm.add_constant(np.array(years_list))
birth_model = sm.OLS(cbr_hist, X_yr).fit()
print(f'Модель рождаемости (R2 = {birth_model.rsquared:.3f}): наклон = {birth_model.params[1]:.5f}')

start_future = years_list[-1] + 1
future_years = np.arange(start_future, start_future + 10)
cbr_pred = np.clip(birth_model.predict(sm.add_constant(future_years)), cbr_hist.min() * 0.85, cbr_hist.max() * 1.15)
share_boys = np.mean([df_spb_m[yr].iloc[0] / births_hist[i] for i, yr in enumerate(years_list)])

plt.figure(figsize=(9, 5))
plt.plot(years_list, cbr_hist * 1000, 'o-', label=f'Факт ({years_list[0]}–{years_list[-1]})', color='green')
plt.plot(future_years, cbr_pred * 1000, 's--', label='Линейный прогноз на 10 лет', color='orange')
plt.xticks(np.arange(years_list[0], future_years[-1] + 1, 2))
plt.title('Специальный коэффициент рождаемости (на 1000 женщин 15–49 лет)', fontweight='bold')
plt.xlabel('Год', style='italic')
plt.ylabel('Рождений на 1000 женщин 15–49 лет', style='italic')
plt.legend()
plt.grid(linestyle='--')
plt.tight_layout()
plt.show()
plt.tight_layout()
plt.show()

# прогноз структуры населения района на 5 и 10 лет
pop_f = np.array([gdf_m[f'g{a}'].sum() for a in range(101)], dtype=float)
pop_m = np.array([gdf_m[f'm{a}'].sum() for a in range(101)], dtype=float)

def forecast_population(pf, pm, years):
    f_cur, m_cur = pf.copy(), pm.copy()
    for step_yr in range(years):
        births = f_cur[15:50].sum() * cbr_pred[step_yr]
        f_next = np.zeros(101)
        m_next = np.zeros(101)
        f_next[0] = births * (1 - share_boys)
        m_next[0] = births * share_boys
        f_next[1:] = f_cur[:-1] * surv_f
        m_next[1:] = m_cur[:-1] * surv_m
        f_next[-1] += f_cur[-1] * surv_f[-1]
        m_next[-1] += m_cur[-1] * surv_m[-1]
        f_cur, m_cur = f_next, m_next
    return f_cur, m_cur

f_5, m_5 = forecast_population(pop_f, pop_m, 5)
f_10, m_10 = forecast_population(pop_f, pop_m, 10)
print(f'Население района: сейчас={int(pop_f.sum()+pop_m.sum())}, через 5 лет={int(f_5.sum()+m_5.sum())}, через 10 лет={int(f_10.sum()+m_10.sum())}')

fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(ages, pop_f + pop_m, label='Текущее население', color='green', linewidth=2)
ax.plot(ages, f_5 + m_5, label='Прогноз через 5 лет', color='blue', linestyle='--')
ax.plot(ages, f_10 + m_10, label='Прогноз через 10 лет', color='red', linestyle='-.')
ax.set_title('Прогноз возрастной структуры населения Петроградского района на 5 и 10 лет', fontweight='bold')
ax.set_xlabel('Возраст, лет', style='italic')
ax.set_ylabel('Численность населения, чел.', style='italic')
ax.legend()
ax.grid(linestyle='--')
fig.tight_layout()
plt.show()


# прогноз населения и событий в жилых домах на 5 и 10 лет
def forecast_houses_events(gdf_base, years):
    gdf_fut = gdf_base.copy()
    f_mat = gdf_fut[g_cols].values.astype(float)
    m_mat = gdf_fut[m_cols].values.astype(float)
    s_f_house = np.minimum(surv_f, 1.0)
    s_m_house = np.minimum(surv_m, 1.0)
    for step_yr in range(years):
        births_house = f_mat[:, 15:50].sum(axis=1) * cbr_pred[step_yr]
        f_next = np.zeros_like(f_mat)
        m_next = np.zeros_like(m_mat)
        f_next[:, 0] = births_house * (1 - share_boys)
        m_next[:, 0] = births_house * share_boys
        f_next[:, 1:] = f_mat[:, :-1] * s_f_house
        m_next[:, 1:] = m_mat[:, :-1] * s_m_house
        f_mat, m_mat = f_next, m_next

    tot_fut = f_mat.sum(axis=1) + m_mat.sum(axis=1)
    gdf_fut['log_pop'] = np.log1p(tot_fut)
    den_fut = np.where(tot_fut > 0, tot_fut, np.nan)
    for name, grp_ages in age_groups.items():
        grp_sum = f_mat[:, list(grp_ages)].sum(axis=1) + m_mat[:, list(grp_ages)].sum(axis=1)
        gdf_fut[f'share_{name}'] = np.nan_to_num(grp_sum / den_fut * 100, nan=0.0)

    X_fut = sm.add_constant(gdf_fut[reg_features])
    return poisson_model.predict(X_fut)

gdf_m['pred_events_5y'] = forecast_houses_events(gdf_m, 5)
gdf_m['pred_events_10y'] = forecast_houses_events(gdf_m, 10)
print(f"Событий в районе: факт={gdf_m['events_count'].sum():.1f}, "
      f"прогноз 5 лет={gdf_m['pred_events_5y'].sum():.1f}, "
      f"прогноз 10 лет={gdf_m['pred_events_10y'].sum():.1f}")

# карта прогнозирования событий на 5 и 10 лет
fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharex=True, sharey=True)
for ax, col, title in zip(axes, ['pred_events_5y', 'pred_events_10y'], ['Прогноз событий через 5 лет', 'Прогноз событий через 10 лет']):
    gdf_m.plot(column=col, cmap='YlOrRd', markersize=gdf_m[col] * 120 + 8, legend=True, alpha=0.85, ax=ax, legend_kwds={'label': 'Ожидаемое число событий', 'shrink': 0.6})
    ax.set_xlabel('Восточное смещение, м', style='italic')
    ax.set_ylabel('Северное смещение, м', style='italic')
    ax.set_title(title, fontweight='bold')
    ax.set_aspect('equal')
fig.tight_layout()
plt.show()
