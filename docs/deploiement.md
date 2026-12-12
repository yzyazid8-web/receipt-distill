# Déploiement sur Azure Container Apps

Une application, `receipt-distill` : 2 vCPU, 4 Gio, de 0 à 1 réplica, image publique de ghcr.io.
Plan Consumption, dans un environnement existant.

## Premier déploiement
```powershell
az group create --name rg-receipt-distill --location francecentral
$sha = gh run list --workflow image.yml --branch main --status success --limit 1 --json headSha -q ".[0].headSha"
$image = "ghcr.io/yzyazid8-web/receipt-distill:$sha"
az deployment group create --resource-group rg-receipt-distill --template-file infra/main.bicep --parameters image=$image --confirm-with-what-if --query properties.outputs.url.value --output tsv
```
`$sha` est le commit de la dernière image publiée par le workflow « Image ».

## Vérifier
```powershell
python scripts/tester_image.py https://<adresse>
```
La première ligne mesure le réveil si l'application était à zéro réplica.

## Nouvelle version
Relancer les trois dernières commandes du premier déploiement après la publication de l'image.

## Arrêter
Dans le portail, ouvrir l'application et cliquer sur « Arrêter ». Pour tout supprimer :
`az group delete --name rg-receipt-distill`.

## Coût
- Quota gratuit mensuel partagé par toutes les applications de l'abonnement : 180 000 vCPU-s et
  360 000 Gio-s, soit 25 h de ce service.
- Au-delà, environ 0,22 $ par heure de réplica actif, donc environ 155 $ par mois au pire (un seul
  réplica, jamais éteint). Un budget avec alertes prévient, mais ne coupe rien.
