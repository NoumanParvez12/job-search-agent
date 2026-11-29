SELECT
  SUM(title LIKE '%&amp%' OR description LIKE '%&amp%') AS amp,
  SUM(description LIKE '%&nbsp%') AS nbsp,
  SUM(description LIKE '%&#%') AS numeric_entities,
  SUM(description LIKE '%&quot%' OR description LIKE '%&lt%' OR description LIKE '%&gt%') AS other
FROM jobs