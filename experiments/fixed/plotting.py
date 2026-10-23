SECTION42_SOLVER_COLUMNS = ('Direct LS', 'Col Norm (rcond=1e-10)', 'Col Norm (rcond=1e-12)', 'Col Norm (rcond=1e-14)', 'Pivited QR', 'MFS-SVD')

def section42_wide_table(df_domain_q, metric):
    """Return exactly the publication table used by one Section 4.2.1 figure."""
    neuron_counts = sorted({int(row['N_qK']) for _, row in df_domain_q.iterrows()})
    lookup = {(int(row['N_qK']), str(row['solver_label'])): float(row[metric]) for _, row in df_domain_q.iterrows()}
    rows = []
    for neurons in neuron_counts:
        item = {'Number of Neurons': int(neurons)}
        for solver_label in SECTION42_SOLVER_COLUMNS:
            item[solver_label] = lookup.get((neurons, solver_label), np.nan)
        rows.append(item)
    return pd.DataFrame(rows)

def plot_solver_selection(df):
    """Create three separate figures for every (domain,q) solver study."""
    if plt is None:
        raise RuntimeError('matplotlib is required for plotting.')
    metrics = (('train_residual', 'Training Error', 'training_error'), ('rel_l2_error', 'Relative $L_2$ Error', 'relative_l2_error'), ('solver_eff_cond', 'Condition Number', 'condition_number'))
    figures = {}
    for domain_name in ('circle', 'square', 'triangle'):
        for q in Q_SOLVER_LIST:
            selected = df[(df['domain'] == domain_name) & (df['q'] == q)]
            for metric, ylabel, metric_key in metrics:
                wide = section42_wide_table(selected, metric)
                print_plot_df(f'Section 4.2.1 {domain_name}, q={q}: {ylabel}', wide)
                fig, ax = plt.subplots(figsize=(8, 5.5))
                neurons = np.asarray(wide['Number of Neurons'], dtype=np.float64)
                for solver_label in SECTION42_SOLVER_COLUMNS:
                    values = np.asarray(wide[solver_label], dtype=np.float64)
                    ax.plot(neurons, values, marker='o', linewidth=1.5, label=solver_label)
                ax.set_yscale('log')
                ax.set_xlabel('Number of Neurons')
                ax.set_ylabel(ylabel)
                ax.set_title(f'{domain_name.capitalize()}, q={q}: {ylabel}')
                ax.grid(True, which='both', alpha=0.3)
                ax.legend(fontsize=8, ncol=2)
                fig.tight_layout()
                figures[domain_name, int(q), metric_key] = fig
    return figures

def plot_rank_map(df_domain, title, cost_column='multisource_cost_q2N', cost_label='Multi-source image coefficients $q^2N_{q,K}$'):
    if plt is None:
        raise RuntimeError('matplotlib is required for plotting.')
    print_plot_df(title, df_domain)
    pivot_rank = df_domain.pivot(index='q', columns='K', values='rank').reindex(index=Q_LIST, columns=K_LIST)
    pivot_cost = df_domain.pivot(index='q', columns='K', values=cost_column).reindex(index=Q_LIST, columns=K_LIST)
    rank_mat = pivot_rank.values.astype(float)
    cost_mat = pivot_cost.values.astype(float)
    fig, ax = plt.subplots(figsize=(12, 7))
    im = ax.imshow(rank_mat, origin='lower', aspect='auto', cmap='inferno')
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('Effective rank')
    ax.set_xticks(np.arange(len(K_LIST)))
    ax.set_xticklabels(K_LIST)
    ax.set_yticks(np.arange(len(Q_LIST)))
    ax.set_yticklabels(Q_LIST)
    ax.set_xlabel('Number of lattice layers K')
    ax.set_ylabel('Cell partition factor q')
    ax.set_title(title)
    Xc, Yc = np.meshgrid(np.arange(len(K_LIST)), np.arange(len(Q_LIST)))
    try:
        cs = ax.contour(Xc, Yc, cost_mat, colors='cyan', linewidths=1.5)
        ax.clabel(cs, inline=True, fontsize=8, fmt=lambda x: f'{int(x)}')
        proxy = ax.plot([], [], color='cyan', linewidth=1.5, label=cost_label)[0]
        ax.legend(handles=[proxy], loc='upper left', frameon=True)
    except Exception as exc:
        print('Contour skipped:', exc)
    for i, q in enumerate(Q_LIST):
        for j, K in enumerate(K_LIST):
            val = rank_mat[i, j]
            if not np.isnan(val):
                ax.text(j, i, f'{int(round(val))}', ha='center', va='center', color='white', fontsize=8)
    fig.tight_layout()
    return (fig, rank_mat, cost_mat)

def plot_quadrature_curve(df_domain, title):
    if plt is None:
        raise RuntimeError('matplotlib is required for plotting.')
    data = df_domain.sort_values('M')
    print_plot_df(title, data)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(data['M'], data['rel_l2_error'], marker='o', label='LGNN')
    valid = data[np.isfinite(data['rel_l2_error']) & (data['rel_l2_error'] > 0)]
    if len(valid):
        M0 = float(valid['M'].iloc[0])
        E0 = float(valid['rel_l2_error'].iloc[0])
        M_ref = np.asarray(valid['M'], dtype=np.float64)
        second_order = E0 * (M_ref / M0) ** (-2.0)
        ax.plot(M_ref, second_order, 'k--', linewidth=1.5, label='$O(M^{-2})$')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Grid size M')
    ax.set_ylabel('Reported relative L2 error')
    ax.set_title(title)
    ax.grid(True, which='both', alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig
