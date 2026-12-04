Welcome to repository of the project "Markov generative jump generators for molecular conformational sampling."

model : Contains 'engine.py' : which contains all the three generator models namely collective , multi scale and low rank
 It also contains training and sampling functions

Collective : model.py : Builds the collective model from engine.py
             train.py : runs training for collective model
             sample.py : samples from collective model



Multiscale : model.py : Builds the multiscale model from engine.py
             train.py : runs training for multiscale model
             sample.py : samples from multiscale model





LowRank : model.py : Builds the low rank model from engine.py
             train.py : runs training for low rank model
             sample.py : samples from low rank model



run_all_generators.sh : trains all models
sample_all.sh : samples from all saved models



             
