"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 3, Part 2: The Missing Neighbor Problem

Contributors:

    Full name : Mirna Walid
    Student ID: 223104705
    Contribution: Global neighbor preservation, NP@10, missing neighbor analysis, and boundary relaxation.

    Full name : Judy Amr
    Student ID: 223102556
    Contribution: Global versus cluster-restricted baseline comparison.

    Full name : Reem Ahmed
    Student ID: A20000375
    Contribution: Boundary-relaxed versus strict clustering comparison in the final decision.
"""
from section3_common import *
def predict_relaxed(u,item,R,means,sim_row,raters,labels,k=K_NEIGHBORS,extra=0):
    col=raters[item]; cand=col.row; vals=col.data
    keep=cand!=u; cand=cand[keep]; vals=vals[keep]
    if len(cand)==0:
        return np.nan,0,False
    scores=sim_row[cand]
    keep=scores>0; cand=cand[keep]; vals=vals[keep]; scores=scores[keep]
    if len(cand)==0:
        return np.nan,0,False
    allowed=labels==labels[u]
    inside=allowed[cand]
    in_idx=np.flatnonzero(inside)
    out_idx=np.flatnonzero(~inside)
    in_idx=in_idx[np.argsort(scores[in_idx])[::-1]]
    out_idx=out_idx[np.argsort(scores[out_idx])[::-1]]
    n_out=min(extra,len(out_idx),k)
    n_in=min(k-n_out,len(in_idx))
    chosen=np.r_[in_idx[:n_in],out_idx[:n_out]]
    if len(chosen)==0:
        return np.nan,0,False
    order=np.argsort(scores[chosen])[::-1]
    chosen=chosen[order][:k]
    s=scores[chosen]; users=cand[chosen]; ratings=vals[chosen]
    den=np.sum(np.abs(s))
    if den<=1e-12:
        return np.nan,0,False
    used_cross=bool(np.any(~allowed[users]))
    return float(np.clip(means[u]+np.sum(s*(ratings-means[users]))/den,1,5)),len(chosen),used_cross
def evaluate_relaxed(test,R,means,sim,raters,labels,extra=0,k=K_NEIGHBORS):
    actual=[]; pred=[]; used=[]; cross=[]
    for row in test.itertuples(index=False):
        u=int(row.u); item=int(row.i)
        p,n,xc=predict_relaxed(u,item,R,means,sim[u],raters,labels,k,extra)
        actual.append(float(row.rating)); pred.append(p); used.append(n); cross.append(xc)
    a=np.asarray(actual); p=np.asarray(pred); valid=np.isfinite(p); err=p[valid]-a[valid]
    return {
        'MAE':float(np.mean(np.abs(err))) if valid.any() else np.nan,
        'RMSE':float(np.sqrt(np.mean(err**2))) if valid.any() else np.nan,
        'coverage':float(valid.mean()) if len(valid) else 0.0,
        'predictions':int(valid.sum()),
        'evaluated':len(a),
        'cross_cluster_predictions':int(np.sum(np.asarray(cross)&valid)),
        'cross_cluster_fraction':float(np.mean(np.asarray(cross)[valid])) if valid.any() else 0.0
    },p
def main():
    start=time.perf_counter()
    df,train,test,R,M,C,means,users,items,raters=load_data()
    t0=time.perf_counter()
    sim,co,simtime=similarities(C,M)
    sim_cost=time.perf_counter()-t0
    labels10,wcss10,sil10,fit10=fit_clusters(R,M,10)
    n_users=R.shape[0]
    neighbor_rows=[]
    preservation=[]
    for u in range(n_users):
        scores=sim[u].copy()
        scores[u]=-np.inf
        pos=np.flatnonzero(np.isfinite(scores)&(scores>0))
        order=pos[np.argsort(scores[pos])[::-1]]
        global_top=order[:K_NEIGHBORS]
        same_cluster=0
        for rank,v in enumerate(global_top,start=1):
            in_cluster=bool(labels10[v]==labels10[u])
            if in_cluster:
                same_cluster+=1
            neighbor_rows.append({
                'user_index':u,
                'user_id_original':str(users[u]),
                'cluster_id':int(labels10[u]),
                'rank':rank,
                'neighbor_index':int(v),
                'neighbor_user_id':str(users[v]),
                'neighbor_cluster_id':int(labels10[v]),
                'similarity':float(scores[v]),
                'same_cluster_as_target':int(in_cluster)
            })
        np10=same_cluster/10.0
        preservation.append({
            'user_index':u,
            'user_id_original':str(users[u]),
            'cluster_id':int(labels10[u]),
            'global_top10_available':len(global_top),
            'preserved_in_cluster':same_cluster,
            'excluded_from_cluster':len(global_top)-same_cluster,
            'NP_at_10':np10
        })
    neigh_df=pd.DataFrame(neighbor_rows)
    save(neigh_df,'section3_part2_global_top10_with_cluster.csv')
    pres=pd.DataFrame(preservation)
    save(pres,'section3_part2_user_neighbor_preservation.csv')
    avg_np=float(pres['NP_at_10'].mean())
    pd.DataFrame([{'average_NP_at_10':avg_np,'n_users':n_users,'K_clusters':10}]).to_csv(OUT/'section3_part2_average_NP10.csv',index=False)
    worst=pres.sort_values(['NP_at_10','global_top10_available']).head(5)
    save(worst,'section3_part2_five_lowest_preservation_users.csv')
    detail=[]
    for rec in worst.itertuples(index=False):
        u=int(rec.user_index)
        ut=test[test.u==u]
        t_g=time.perf_counter(); gm,_=evaluate(ut,R,means,sim,raters); tg=time.perf_counter()-t_g
        t_c=time.perf_counter(); cm,_=evaluate(ut,R,means,sim,raters,labels=labels10); tc=time.perf_counter()-t_c
        for mode,met,rt in [('global',gm,tg),('strict_cluster',cm,tc)]:
            detail.append({
                'user_index':u,
                'user_id_original':rec.user_id_original,
                'cluster_id':int(labels10[u]),
                'NP_at_10':rec.NP_at_10,
                'model':mode,
                'test_pairs':met['evaluated'],
                'predictions':met['predictions'],
                'coverage':met['coverage'],
                'MAE':met['MAE'],
                'RMSE':met['RMSE'],
                'runtime_s':rt
            })
    save(pd.DataFrame(detail),'section3_part2_five_lowest_users_errors.csv')
    t_g=time.perf_counter(); gm,_=evaluate(test,R,means,sim,raters); time_global=time.perf_counter()-t_g
    t_s=time.perf_counter(); strict,_=evaluate(test,R,means,sim,raters,labels=labels10); time_strict=time.perf_counter()-t_s
    save(pd.DataFrame([
        {'model':'global','MAE':gm['MAE'],'RMSE':gm['RMSE'],'coverage':gm['coverage'],'predictions':gm['predictions'],'evaluated':gm['evaluated'],'runtime_s':time_global},
        {'model':'strict_cluster','MAE':strict['MAE'],'RMSE':strict['RMSE'],'coverage':strict['coverage'],'predictions':strict['predictions'],'evaluated':strict['evaluated'],'runtime_s':time_strict}
    ]),'section3_part2_global_vs_cluster.csv')
    relax_rows=[]
    for extra in [0,1,3,5]:
        t_r=time.perf_counter()
        met,_=evaluate_relaxed(test,R,means,sim,raters,labels10,extra=extra)
        rt=time.perf_counter()-t_r
        relax_rows.append({
            'extra_boundary_neighbors':extra,
            'MAE':met['MAE'],
            'RMSE':met['RMSE'],
            'coverage':met['coverage'],
            'predictions':met['predictions'],
            'evaluated_test_pairs':met['evaluated'],
            'predicted_pairs_using_cross_cluster_neighbors':met['cross_cluster_predictions'],
            'cross_cluster_fraction_of_predicted_pairs':met['cross_cluster_fraction'],
            'runtime_s':rt
        })
    save(pd.DataFrame(relax_rows),'section3_part2_boundary_relaxation.csv')
    per=[]
    for u in range(n_users):
        ut=test[test.u==u]
        if ut.empty:
            continue
        for mode,labs in [('global',None),('strict_cluster',labels10)]:
            met,_=evaluate(ut,R,means,sim,raters,labels=labs)
            per.append({
                'user_index':u,
                'NP_at_10':float(pres.loc[pres.user_index==u,'NP_at_10'].iloc[0]),
                'model':mode,
                'MAE':met['MAE'],
                'RMSE':met['RMSE'],
                'coverage':met['coverage'],
                'test_pairs':met['evaluated'],
                'predictions':met['predictions']
            })
    perdf=pd.DataFrame(per)
    save(perdf,'section3_part2_preservation_vs_error.csv')
    cor=[]
    for mode,g in perdf.dropna(subset=['MAE']).groupby('model'):
        cor.append({
            'model':mode,
            'users_with_MAE':len(g),
            'correlation_NP10_vs_MAE':g['NP_at_10'].corr(g['MAE']),
            'correlation_NP10_vs_RMSE':g['NP_at_10'].corr(g['RMSE'])
        })
    save(pd.DataFrame(cor),'section3_part2_preservation_error_correlations.csv')
    k_rows=[]
    for k in [5,10,20]:
        t_fit=time.perf_counter()
        labels_k,wcss_k,sil_k,fit_k=fit_clusters(R,M,k)
        fit_elapsed=time.perf_counter()-t_fit
        sizes=pd.Series(labels_k).value_counts().sort_index()
        np_list=[]
        preserved_total=0
        excluded_total=0
        for u in range(n_users):
            scores=sim[u].copy(); scores[u]=-np.inf
            pos=np.flatnonzero(np.isfinite(scores)&(scores>0))
            order=pos[np.argsort(scores[pos])[::-1]]
            global_top=order[:K_NEIGHBORS]
            same=int(sum(labels_k[v]==labels_k[u] for v in global_top))
            np_list.append(same/10.0)
            preserved_total+=same
            excluded_total+=len(global_top)-same
        t_pred=time.perf_counter()
        met_strict,_=evaluate(test,R,means,sim,raters,labels=labels_k)
        pred_elapsed=time.perf_counter()-t_pred
        k_rows.append({
            'K':k,
            'average_NP_at_10':float(np.mean(np_list)),
            'preserved_global_top10_total':preserved_total,
            'excluded_global_top10_total':excluded_total,
            'exclusion_pct':100.0*excluded_total/max(1,preserved_total+excluded_total),
            'min_cluster_size':int(sizes.min()),
            'max_cluster_size':int(sizes.max()),
            'mean_cluster_size':float(sizes.mean()),
            'strict_MAE':met_strict['MAE'],
            'strict_RMSE':met_strict['RMSE'],
            'strict_coverage':met_strict['coverage'],
            'strict_predictions':met_strict['predictions'],
            'fit_time_s':fit_k,
            'predict_time_s':pred_elapsed,
            'silhouette':sil_k
        })
    save(pd.DataFrame(k_rows),'section3_part2_K_preservation_comparison.csv')
    cost=pd.DataFrame([
        {'stage':'global_similarity','runtime_s':sim_cost},
        {'stage':'global_prediction','runtime_s':time_global},
        {'stage':'strict_cluster_prediction','runtime_s':time_strict},
        {'stage':'boundary_relax_0','runtime_s':relax_rows[0]['runtime_s'],'cross_cluster_pairs':relax_rows[0]['predicted_pairs_using_cross_cluster_neighbors']},
        {'stage':'boundary_relax_1','runtime_s':relax_rows[1]['runtime_s'],'cross_cluster_pairs':relax_rows[1]['predicted_pairs_using_cross_cluster_neighbors']},
        {'stage':'boundary_relax_3','runtime_s':relax_rows[2]['runtime_s'],'cross_cluster_pairs':relax_rows[2]['predicted_pairs_using_cross_cluster_neighbors']},
        {'stage':'boundary_relax_5','runtime_s':relax_rows[3]['runtime_s'],'cross_cluster_pairs':relax_rows[3]['predicted_pairs_using_cross_cluster_neighbors']}
    ])
    save(cost,'section3_part2_computational_cost.csv')
    q35_examples=[]
    rng=np.random.default_rng(SEED)
    sample_u=rng.choice(n_users,size=min(200,n_users),replace=False)
    for u in sample_u:
        same=np.flatnonzero(labels10==labels10[u])
        same=same[same!=u]
        other=np.flatnonzero(labels10!=labels10[u])
        if len(same)==0 or len(other)==0:
            continue
        best_same=float(np.nanmax(sim[u,same])) if len(same) else np.nan
        best_other=float(np.nanmax(sim[u,other])) if len(other) else np.nan
        if np.isfinite(best_other) and np.isfinite(best_same) and best_other>best_same:
            v_same=int(same[np.nanargmax(sim[u,same])])
            v_other=int(other[np.nanargmax(sim[u,other])])
            q35_examples.append({'user':int(u),'best_same_cluster_sim':best_same,'best_other_cluster_sim':best_other,'same_neighbor':v_same,'other_neighbor':v_other})
            if len(q35_examples)>=5:
                break
    save(pd.DataFrame(q35_examples),'section3_part2_q35_cross_cluster_higher_sim.csv')
    kdf=pd.DataFrame(k_rows)
    note=f"""SECTION 3 PART 2 - THE MISSING NEIGHBOR PROBLEM
Student: Mirna Walid (223104705)
Seed={SEED}; K_neighbors={K_NEIGHBORS}; main clustering K=10; also K in {{5,10,20}} for Q3.8.

EQUATIONS
Mean-centred cosine (training only, co-rated items P with |P|>=2):
  sim(u,v)= sum_p (r_up-mu_u)(r_vp-mu_v) / (sqrt(sum_p (r_up-mu_u)^2) * sqrt(sum_p (r_vp-mu_v)^2))
Prediction (k maximum positive neighbors who rated the item):
  r_hat(u,i)= mu_u + sum_v sim(u,v)*(r_vi-mu_v) / sum_v |sim(u,v)|
NP@10(u)= |N10_global(u) intersect C(u)| / 10
  N10_global(u)=top-10 positive global neighbors of u; C(u)=other users in u's cluster.
Boundary relaxation with extra=e: reserve up to e slots for the strongest cross-cluster neighbors (even when >=k in-cluster candidates exist); fill remaining slots with in-cluster neighbors. Predictions undefined when no usable neighbor remains.

RESULTS (reproducible subset)
Global similarity time: {sim_cost:.2f}s
Average NP@10 (K=10): {avg_np:.4f}
Global: MAE={gm['MAE']:.5f}, RMSE={gm['RMSE']:.5f}, coverage={gm['coverage']:.4f}, runtime={time_global:.2f}s
Strict cluster: MAE={strict['MAE']:.5f}, RMSE={strict['RMSE']:.5f}, coverage={strict['coverage']:.4f}, runtime={time_strict:.2f}s
Boundary relaxation: see section3_part2_boundary_relaxation.csv
K comparison: see section3_part2_K_preservation_comparison.csv
Cost: see section3_part2_computational_cost.csv

Q3.5 Can two users in different clusters be more similar than two users in the same cluster?
Yes. Feature-space KMeans and pairwise mean-centred cosine are different criteria. {len(q35_examples)} sample cases where a user's best cross-cluster similarity exceeds its best same-cluster similarity are in section3_part2_q35_cross_cluster_higher_sim.csv.

Q3.6 If clustering removes 80% of candidates but preserves only 40% of the original top-10, is this necessarily a good trade-off?
No. Cost falls with candidate reduction, but preserving only 40% of the original top-10 discards most of the strongest evidence. Acceptability depends on measured strict vs global MAE/RMSE and coverage (section3_part2_global_vs_cluster.csv and the K table), not on candidate count alone.

Q3.7 Does restoring the excluded neighbors always improve prediction accuracy?
No. With extra in {{0,1,3,5}} the reserved cross-cluster slots can raise, leave unchanged, or lower MAE depending on whether those neighbors help the requested item. Measured MAE/RMSE/coverage and the fraction of predictions that actually used a cross-cluster neighbor are in section3_part2_boundary_relaxation.csv.

Q3.8 How does the number of clusters affect the probability of excluding useful neighbors?
Larger K yields smaller clusters, lower average NP@10 and higher exclusion percentage; smaller K preserves more of the global top-10. Values for K=5,10,20 (NP@10, preserved/excluded totals, exclusion %, cluster sizes, strict MAE/coverage, fit/predict times) are in section3_part2_K_preservation_comparison.csv.

Runtime total={time.perf_counter()-start:.1f}s.
"""
    write_note('section3_part2_results.txt',note)
    print('Part 2 complete:',OUT)
if __name__=='__main__':
    main()
