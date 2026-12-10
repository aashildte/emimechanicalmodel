#! /bin/bash

export OMP_NUM_THREADS=1
for nuc in 1 2; do
    for id in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
	m="meshes/cell_geometries_more/cell_${id}_with_${nuc}_nuclei.h5"
	ls $m
	#mpirun -n 2 python scripts/active_contraction_sarcomere_model.py -m $m -o /data1/aashild/sarcomere_model_final/angle_dispersion -tm 500 -t 500 &
    done
    wait
    for id in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
    	m="meshes/cell_geometries_more/cell_${id}_with_${nuc}_nuclei.h5"
    	ls $m
    	#mpirun -n 2 python scripts/active_contraction_sarcomere_model.py -m $m -o /data1/aashild/sarcomere_model_final_v5/angle_dispersion_iso -tm 500 -t 500 --isometric &
    done
    wait
done

# 0 = idealized cell, 1 = most varying cell
for id in 0 1; do
    for nuc in 1; do
	for sc in 0.25 0.5 1.0 2.0 4.0; do
		m="meshes/cell_geometries_more/cell_${id}_with_${nuc}_nuclei.h5"
		ls $m
		mpirun -n 2 python scripts/active_contraction_sarcomere_model.py -m $m -o /data1/aashild/sarcomere_model_final_v5/OFAT_analysis -tm 137 -t 137 --z-line-scale-factor $sc --connections-scale-factor $sc &	
		#mpirun -n 2 python scripts/active_contraction_sarcomere_model.py -m $m -o /data1/aashild/sarcomere_model_final_v5/OFAT_analysis -tm 137 -t 137 --z-line-scale-factor $sc &
		#mpirun -n 2 python scripts/active_contraction_sarcomere_model.py -m $m -o /data1/aashild/sarcomere_model_final_v5/OFAT_analysis -tm 137 -t 137 --connections-scale-factor $sc &	
		#mpirun -n 2 python scripts/active_contraction_sarcomere_model.py -m $m -o /data1/aashild/sarcomere_model_final_v5/OFAT_analysis -tm 137 -t 137 --cytoskeleton-scale-factor $sc &
		#mpirun -n 2 python scripts/active_contraction_sarcomere_model.py -m $m -o /data1/aashild/sarcomere_model_final_v5/OFAT_analysis -tm 137 -t 137 --nucleus-scale-factor $sc &
		#mpirun -n 2 python scripts/active_contraction_sarcomere_model.py -m $m -o /data1/aashild/sarcomere_model_final_v5/OFAT_analysis -tm 137 -t 137 --tension-scale-factor $sc --sarcomere-scale-factor $sc &
		mpirun -n 2 python scripts/active_contraction_sarcomere_model.py -m $m -o /data1/aashild/sarcomere_model_final_v5/OFAT_analysis_iso -tm 137 -t 137 --z-line-scale-factor $sc --connections-scale-factor $sc --isometric &
		#mpirun -n 2 python scripts/active_contraction_sarcomere_model.py -m $m -o /data1/aashild/sarcomere_model_final_v5/OFAT_analysis_iso -tm 137 -t 137 --z-line-scale-factor $sc --isometric &
		#mpirun -n 2 python scripts/active_contraction_sarcomere_model.py -m $m -o /data1/aashild/sarcomere_model_final_v5/OFAT_analysis_iso -tm 137 -t 137 --connections-scale-factor $sc --isometric &	
		#mpirun -n 2 python scripts/active_contraction_sarcomere_model.py -m $m -o /data1/aashild/sarcomere_model_final_v5/OFAT_analysis_iso -tm 137 -t 137 --cytoskeleton-scale-factor $sc --isometric &
		#mpirun -n 2 python scripts/active_contraction_sarcomere_model.py -m $m -o /data1/aashild/sarcomere_model_final_v5/OFAT_analysis_iso -tm 137 -t 137 --nucleus-scale-factor $sc --isometric &
		#mpirun -n 2 python scripts/active_contraction_sarcomere_model.py -m $m -o /data1/aashild/sarcomere_model_final_v5/OFAT_analysis_iso -tm 137 -t 137 --tension-scale-factor $sc --sarcomere-scale-factor $sc --isometric &
		wait
	done
    done
done

