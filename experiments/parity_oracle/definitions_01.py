def print_df(title, df, max_rows=200, float_format='{:.6e}'):
    print('\n' + '=' * 100)
    print(title)
    print('=' * 100)
    if len(df) > max_rows:
        print(f'[showing first {max_rows} of {len(df)} rows]')
        dshow = df.head(max_rows)
    else:
        dshow = df
    with pd.option_context('display.max_rows', max_rows, 'display.max_columns', None, 'display.width', 240, 'display.float_format', lambda x: float_format.format(x)):
        print(dshow)

def print_plot_df(title, df, columns=None, show_index=True):
    """Print every row used by a figure in a copyable table."""
    if not PRINT_ALL_FIGURE_DATA:
        return
    data = df.copy()
    if columns is not None:
        available = [name for name in columns if name in data.columns]
        data = data[available]
    if show_index:
        print_df(f'Figure data: {title}', data, max_rows=max(10000, len(data)))
        return
    print('\n' + '=' * 100)
    print(f'Figure data: {title}')
    print('=' * 100)
    with pd.option_context('display.max_rows', max(10000, len(data)), 'display.max_columns', None, 'display.width', 100000, 'display.float_format', lambda value: f'{value:.6e}'):
        print(data.to_string(index=False))

def print_matrix_table(title, matrix, row_values, col_values, value_format='{:.6e}'):
    print('\n' + '=' * 100)
    print(title)
    print('=' * 100)
    print('q\\K\t' + '\t'.join((str(c) for c in col_values)))
    for q, row in zip(row_values, matrix):
        vals = []
        for v in row:
            if np.isnan(v):
                vals.append('nan')
            elif isinstance(v, (np.integer, int)) or float(v).is_integer():
                vals.append(str(int(round(float(v)))))
            else:
                vals.append(value_format.format(float(v)))
        print(str(q) + '\t' + '\t'.join(vals))

def rel_l2_np(u, v, mask=None):
    if mask is None:
        mask = np.ones_like(u, dtype=bool)
    diff = np.asarray(u)[mask] - np.asarray(v)[mask]
    ref = np.asarray(v)[mask]
    den = np.linalg.norm(ref.ravel())
    if den == 0:
        return np.nan
    return np.linalg.norm(diff.ravel()) / den

def masked_near_source(X, Y, source, h, base_mask, radius_cells=3.0):
    r = np.sqrt((X - source[0]) ** 2 + (Y - source[1]) ** 2)
    return base_mask & (r > radius_cells * h)

def maybe_savefig(fig, path):
    pass

def maybe_savedf(df, path):
    pass

def maybe_savetxt(text, path):
    pass
