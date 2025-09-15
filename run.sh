
#!/bin/bash
python generate_data.py --out data/student_performance.csv --n 50
python src/clustering_pipeline.py --data data/student_performance.csv --out outputs --use_pca --pca 2 --kmin 2 --kmax 8
