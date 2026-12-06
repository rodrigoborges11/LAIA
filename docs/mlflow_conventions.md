# Convenções MLflow e Variáveis de Ambiente

## Nomes Oficiais
* Registered Model: flight-delay-classifier
* Experiment Name: flight-delay-severity
* Aliases de Promoção: staging e production

## Dicionário de Variáveis
* MLFLOW_TRACKING_URI: http://10.17.0.236:5000 (aponta para a VM1)
* MLFLOW_EXPERIMENT_NAME: flight-delay-severity
* MLFLOW_MODEL_NAME: flight-delay-classifier (suporta também MODEL_NAME)
* FROM_ALIAS: Alias de origem no Model Registry (ex: commit-sha ou staging)
* TO_ALIAS: Alias de destino no Model Registry (ex: staging ou production)

## Workflow sugerido de evidência
1. Treinar o modelo, registar a run em MLflow e manter o `git_sha` e a versão dos dados.
2. Verificar a versão atual do registered model com `python model-promotion/promote_model.py --model-name flight-delay-classifier --list-aliases`.
3. Promover com `python model-promotion/promote_model.py --from-alias staging --to-alias production`.
4. Usar o alias `production` no build/serving para garantir que o endpoint usa o modelo recomendado.
