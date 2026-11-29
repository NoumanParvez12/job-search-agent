SELECT formatted_experience_level, COUNT(*) AS n
FROM jobs
WHERE LOWER(title) LIKE '%data analyst%' AND LOWER(title) NOT LIKE '%data entry%'
GROUP BY 1 ORDER BY 2 DESC;