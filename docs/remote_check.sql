SELECT COUNT(*) AS python_remote_jobs FROM jobs
WHERE (title LIKE '%python%' OR description LIKE '%python%')
  AND (LOWER(description) LIKE '%remote%' OR LOWER(title) LIKE '%remote%');

SELECT job_id, title, location FROM jobs
WHERE title LIKE '%python%' AND LOWER(description) LIKE '%remote%'
LIMIT 10;

SELECT job_id, title, location,
       LOWER(description) LIKE '%remote%' AS mentions_remote
FROM jobs
WHERE job_id IN (3694101447, 3693057212, 3699084912, 3693051829, 3693067760);