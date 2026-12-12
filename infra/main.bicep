// Service sur Azure Container Apps, dans un environnement existant (un seul par région autorisé).
// Déploiement : voir docs/deploiement.md

@description('Image complète, étiquetée par le commit : ghcr.io/<compte>/receipt-distill:<sha>')
param image string

@description('Environnement Container Apps existant')
param environnement string = 'env-ciblage'

@description('Groupe de ressources de cet environnement')
param groupeEnvironnement string = 'rg-ciblage'

resource env 'Microsoft.App/managedEnvironments@2024-03-01' existing = {
  name: environnement
  scope: resourceGroup(groupeEnvironnement)
}

resource service 'Microsoft.App/containerApps@2024-03-01' = {
  name: 'receipt-distill'
  location: resourceGroup().location
  properties: {
    managedEnvironmentId: env.id
    configuration: {
      ingress: {
        external: true
        targetPort: 8000
        transport: 'http'
      }
    }
    template: {
      containers: [
        {
          name: 'service'
          image: image
          // mêmes limites que le test de charge
          resources: {
            cpu: json('2.0')
            memory: '4Gi'
          }
          // aucune clé Groq : le repli reste indisponible sur la démo publique
          probes: [
            {
              // aucune requête avant que le modèle soit chargé ; un échec ne redémarre rien
              type: 'Readiness'
              httpGet: {
                path: '/sante'
                port: 8000
              }
              periodSeconds: 2
              timeoutSeconds: 5
              failureThreshold: 10
            }
          ]
        }
      ]
      // zéro réplica sans visiteur ; un seul au maximum, ce qui borne la dépense
      scale: {
        minReplicas: 0
        maxReplicas: 1
      }
    }
  }
}

output url string = 'https://${service.properties.configuration.ingress.fqdn}'
