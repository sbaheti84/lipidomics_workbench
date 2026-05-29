$ErrorActionPreference = "Stop"

$APP_NAME = "LipidomicsWorkbench"

Write-Host "Cleaning old builds..."
Remove-Item -Recurse -Force build, dist -ErrorAction SilentlyContinue
Remove-Item -Force "$APP_NAME.spec" -ErrorAction SilentlyContinue

Write-Host "Building Windows app..."

streamlit-desktop-app build app.py `
  --name $APP_NAME `
  --streamlit-options `
    --server.maxUploadSize=1024 `
    --server.enableStaticServing=true `
    --theme.base=light `
    "--theme.primaryColor=#004b87" `
    "--theme.backgroundColor=#ffffff" `
    "--theme.secondaryBackgroundColor=#f0f4f8" `
    "--theme.textColor=#1e293b" `
    "--theme.font=sans serif" `
  --pyinstaller-options `
    --onedir `
    --paths "." `
    --hidden-import adjust_rt_skyline `
    --hidden-import adjust_rt_skyline_enhanced `
    --hidden-import adjust_rt_skyline_enhanced_Apr2 `
    --hidden-import rt_v7_tg `
    --hidden-import Skyline_Normalization `
    --hidden-import Skyline_Normalization_enhanced `
    --hidden-import Skyline_Normalization_mapping_only `
    --hidden-import matplotlib.backends.backend_svg `
    --hidden-import matplotlib.backends.backend_pdf `
    --hidden-import matplotlib.backends.backend_agg `
    --add-data ".streamlit;.streamlit" `
    --collect-all streamlit `
    --collect-all plotly `
    --collect-all openpyxl `
    --collect-all pyteomics `
    --collect-all matplotlib `
    --collect-all scipy `
    --collect-all pandas `
    --collect-all numpy `
    --noconfirm

Write-Host "Build complete."
Write-Host "Output folder: dist\$APP_NAME"