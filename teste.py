from elasticsearch import Elasticsearch

es = Elasticsearch("http://localhost:9200", basic_auth=("elastic", "2+FET6*9jqk2MDPZAN-n"))

mapping = es.indices.get_mapping(index="tweets")
print(mapping["tweets"]["mappings"]["properties"].keys())