"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1 - Section 3: K-Means Clustering

Contributors:

    Full name : Judy Amr
    Student ID: 223102556
    Contribution: Clustering implementation and quality analysis.

    Full name : Reem Ahmed
    Student ID: A20000375
    Contribution: Cluster evaluation metrics.

    Full name : Mirna Walid
    Student ID: 223104705
    Contribution: Cluster fitting and usage.
"""
from section3_common import *
def main():
    start=time.perf_counter(); df,train,test,R,M,C,means,users,items,raters=load_data()
    global_sim,co,global_sim_time=similarities(C,M); gm,_=evaluate(test,R,means,global_sim,raters)
    rows=[]; size_rows=[]; chosen=None
    for kcl in CLUSTER_COUNTS:
        labels,wcss,sil,fit=fit_clusters(R,M,kcl); sizes=np.bincount(labels,minlength=kcl)
        t=time.perf_counter(); cluster_sim=np.zeros_like(global_sim)
        for cid in range(kcl):
            ids=np.flatnonzero(labels==cid)
            if len(ids)<2: continue
            local,_,_=similarities(C[ids],M[ids]); cluster_sim[np.ix_(ids,ids)]=local
        cluster_sim_time=time.perf_counter()-t
        cm,_=evaluate(test,R,means,cluster_sim,raters)
        rows.append({'K':kcl,'WCSS':wcss,'silhouette_sampled':sil,'cluster_fit_seconds':fit,'global_similarity_seconds':global_sim_time,'within_cluster_similarity_seconds':cluster_sim_time,'global_MAE':gm['MAE'],'global_RMSE':gm['RMSE'],'global_coverage':gm['coverage'],'cluster_MAE':cm['MAE'],'cluster_RMSE':cm['RMSE'],'cluster_coverage':cm['coverage'],'cluster_prediction_seconds_included_in_total':np.nan})
        for cid,n in enumerate(sizes): size_rows.append({'K':kcl,'cluster_id':cid,'users':int(n),'fraction_of_users':float(n/len(labels))})
        print(f'K={kcl}: WCSS={wcss:.2f}, silhouette={sil:.4f}, cluster MAE={cm["MAE"]:.4f}, coverage={cm["coverage"]:.3f}')
        if chosen is None or (np.isfinite(sil) and sil>chosen[0]): chosen=(sil,kcl,labels)
    res=pd.DataFrame(rows); save(res,'section3_part1_clustering_results.csv'); save(pd.DataFrame(size_rows),'section3_part1_cluster_sizes.csv')
    fig,ax=plt.subplots(figsize=(8,5)); ax.plot(res.K,res.WCSS,marker='o'); ax.set(xlabel='Number of clusters K',ylabel='WCSS',title='K-means elbow curve'); fig.tight_layout(); fig.savefig(FIG/'section3_part1_wcss.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5)); ax.plot(res.K,res.silhouette_sampled,marker='o'); ax.set(xlabel='Number of clusters K',ylabel='Sampled silhouette score',title='Silhouette by K'); fig.tight_layout(); fig.savefig(FIG/'section3_part1_silhouette.png',dpi=150); plt.close(fig)
    profiles=[]
    if chosen:
        labels=chosen[2]
        for cid in range(max(labels)+1):
            ids=np.flatnonzero(labels==cid); sub=R[ids]; counts=np.asarray((sub>0).sum(axis=0)).ravel(); sums=np.asarray(sub.sum(axis=0)).ravel(); avg=np.divide(sums,counts,out=np.zeros_like(sums),where=counts>0)
            for i in np.argsort(np.where(counts>=3,avg,-1))[-10:][::-1]:
                if counts[i]>=3: profiles.append({'selected_K':chosen[1],'cluster_id':cid,'item_id_original':str(items[i]),'mean_rating':float(avg[i]),'training_ratings':int(counts[i])})
    save(pd.DataFrame(profiles),'section3_part1_cluster_profiles.csv')
    write_note('section3_part1_results.txt',f"""SECTION 3 PART 1 - CLUSTERING-BASED COLLABORATIVE FILTERING\nSeed={SEED}; user/item subset={R.shape[0]}/{R.shape[1]}; train={len(train)}; test={len(test)}.\nSimilarity: mean-centered cosine on co-rated items, at least 2 co-ratings, positive similarities only; k is a maximum of {K_NEIGHBORS}.\nGlobal baseline: MAE={gm['MAE']:.5f}, RMSE={gm['RMSE']:.5f}, coverage={gm['coverage']:.4f}.\nK selection: inspect elbow WCSS and sampled silhouette in saved plots; best sampled silhouette among tested K={chosen[1] if chosen else 'N/A'}.\nMissing predictions are excluded from MAE/RMSE and counted in coverage. Clustering features use training ratings only.\n\n{res.to_string(index=False)}\n\nRuntime={time.perf_counter()-start:.1f}s. Results and figures are in {OUT}.\n""")
    print('Part 1 complete:',OUT)
if __name__=='__main__': main()
