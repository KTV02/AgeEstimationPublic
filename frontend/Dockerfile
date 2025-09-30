# Use a minimal nginx base image
FROM nginx:alpine

# Copy custom nginx config
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Copy frontend static files
COPY index.html /usr/share/nginx/html/

COPY logo.png /usr/share/nginx/html

# Expose port
EXPOSE 80
