# Convenções MLflow e Variáveis de Ambiente

## Nomes Oficiais
* Registered Model: flight-delay-classifier
* Experiment Name: flight-delay-severity
* Aliases de Promoção: staging e production

## Dicionário de Variáveis
* MLFLOW_TRACKING_URI: http://10.17.0.204:5000 (aponta para a VM1)
* MLFLOW_MODEL_NAME: flight-delay-classifier (suporta também MODEL_NAME)
* FROM_ALIAS: Alias de origem no Model Registry (ex: commit-sha ou staging)
* TO_ALIAS: Alias de destino no Model Registry (ex: staging ou production)
