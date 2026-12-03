import vertexai
client = vertexai.Client(project='qwiklabs-gcp-04-142279c65691', location='us-central1') # Using random valid project just in case
print([e.display_name for e in client.agent_engines.list()])
