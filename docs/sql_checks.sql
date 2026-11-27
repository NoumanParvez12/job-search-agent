SELECT work_type, COUNT(*) FROM jobs GROUP BY work_type ORDER BY 2 DESC;
SELECT title, COUNT(*) c FROM jobs GROUP BY title ORDER BY c DESC LIMIT 15;
SELECT category, COUNT(*) FROM job_categories GROUP BY category ORDER BY 2 DESC;
SELECT COUNT(*) FROM jobs WHERE title LIKE '%data%' OR title LIKE '%machine learning%';
SELECT AVG(LENGTH(description)), MIN(LENGTH(description)) FROM jobs;

SELECT title FROM jobs
WHERE title LIKE '%data scien%' OR title LIKE '%machine learning%'
   OR title LIKE '%data engineer%' OR title LIKE '%data analyst%'
   OR title LIKE '% ML %' OR title LIKE '%AI %'
LIMIT 40;

SELECT COUNT(*) FROM jobs
WHERE title LIKE '%data scien%' OR title LIKE '%machine learning%'
   OR title LIKE '%data engineer%' OR title LIKE '%data analyst%';

SELECT COUNT(*) FROM jobs WHERE job_id NOT IN (SELECT job_id FROM job_categories);

SELECT COUNT(*) FROM jobs WHERE title LIKE '%software%' OR title LIKE '%developer%';

SELECT location, COUNT(*) c FROM jobs GROUP BY location ORDER BY c DESC LIMIT 10;