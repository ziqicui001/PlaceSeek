<#
Maintainer script. Re-copies the publishable subset of the private research
workspace into this repository.

Everything is whitelisted by extension, so street-view imagery, model
checkpoints, embedding memmaps and credential files can never be picked up by
accident. Run from anywhere:

    pwsh -File tools/sync_from_workspace.ps1
#>

$ErrorActionPreference = 'Stop'

$SRC = 'D:\AAG\Milano_SVI\lang2img'
$DST = Split-Path -Parent $PSScriptRoot

# Never copy these, whatever the extension whitelist says.
$DENY = @('api_key*', '*.env', '*secret*', '*credential*', '*token*')

function Copy-Subset {
    param(
        [string]$From,
        [string]$To,
        [string[]]$Ext,
        [switch]$Recurse
    )
    $fromPath = Join-Path $SRC $From
    if (-not (Test-Path $fromPath)) {
        Write-Warning "missing source: $From"
        return
    }
    $toPath = Join-Path $DST $To
    New-Item -ItemType Directory -Force -Path $toPath | Out-Null

    $items = Get-ChildItem -LiteralPath $fromPath -File -Recurse:$Recurse |
        Where-Object { $Ext -contains $_.Extension.ToLower() } |
        Where-Object { $_.FullName -notmatch '__pycache__|\\OLD($|\\)' }

    foreach ($item in $items) {
        $denied = $false
        foreach ($pattern in $DENY) { if ($item.Name -like $pattern) { $denied = $true } }
        if ($denied) { Write-Host "  skip (deny-list): $($item.Name)"; continue }

        $relative = $item.FullName.Substring($fromPath.Length).TrimStart('\')
        $target = Join-Path $toPath $relative
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
        Copy-Item -LiteralPath $item.FullName -Destination $target -Force
    }
    Write-Host ("{0,-46} -> {1}  ({2} files)" -f $From, $To, @($items).Count)
}

$PY   = @('.py')
$TEXT = @('.txt', '.md')
$DATA = @('.csv', '.json', '.xlsx')

# --- pipeline source -------------------------------------------------------
Copy-Subset 'PS1_LLMParsing'          'src/intent'                 ($PY + $TEXT)
Copy-Subset '1.1_retrieval_Openclip'  'src/sgm/coarse_clip'        $PY
Copy-Subset '1.2_DINO'                'src/sgm/grounding_dino'     $PY
Copy-Subset '1.3_Qwen3'               'src/sgm/mllm_verify'        ($PY + @('.json', '.txt'))
Copy-Subset '2.1_PP2CLIP'             'src/aam'                    ($PY + @('.txt'))
Copy-Subset '2.2_Ablation_Affective'  'src/aam/ablation'           $PY
Copy-Subset '3_Rerank'                'src/rerank'                 ($PY + $TEXT) -Recurse
Copy-Subset '4_FindTop20'             'src/select_top20'           $PY
Copy-Subset '0_Dataprocessing'        'src/data_prep'              $PY

# --- baselines -------------------------------------------------------------
Copy-Subset '0_M1_CLIP'               'src/baselines/clip'         $PY
Copy-Subset '0_M2_fineturned_Clip'    'src/baselines/ft_clip'      $PY
Copy-Subset '0_B1_SigLIP'             'src/baselines/siglip'       $PY
Copy-Subset '0_M3_Qwen3'              'src/baselines/vqa_qwen3'    ($PY + @('.json'))

# --- parsed queries and prompt banks ---------------------------------------
Copy-Subset '7_QueryTasks/llm_parsed'    'queries/parsed'          ($DATA + @('.txt')) -Recurse
Copy-Subset '7_QueryTasks/llm_parsed_v2' 'queries/parsed_v2'       ($DATA + @('.txt')) -Recurse

# --- evaluation ------------------------------------------------------------
Copy-Subset '5_Evaluation_Annotated'                 'eval/scripts'                     ($PY + $TEXT)
Copy-Subset '7_QueryTasks/annotation_templates'      'eval/annotation_templates'        @('.csv')
Copy-Subset 'PlaceSeek_questionnaire/dataprocess'    'eval/annotation_tool/dataprocess' $PY
Copy-Subset '8_Ablation_SemanticGrounded/scripts'    'eval/ablation_elements/scripts'   $PY
Copy-Subset '8_Ablation_SemanticGrounded/configs'    'eval/ablation_elements/configs'   @('.json')
Copy-Subset '8_Ablation_SemanticGrounded/prompts'    'eval/ablation_elements/prompts'   @('.txt') -Recurse
Copy-Subset '8_Ablation_SemanticGrounded/metrics'    'eval/ablation_elements/metrics'   $DATA
Copy-Subset '8_Ablation_SemanticGrounded/annotations' 'eval/ablation_elements/annotations' @('.xlsx')

# --- results ---------------------------------------------------------------
Copy-Subset '3_Rerank/Rerank_final/Final_Ranking_Tables' 'results/per_query_top20'      @('.csv')
Copy-Subset '4_Analysis'                                 'results/analysis_scripts'     $PY

# --- interactive map demo (static/ holds street-view JPEGs, so it is skipped)
Copy-Subset 'Visualization'           'demo'                       ($PY + @('.toml', '.yaml', '.txt'))
Copy-Subset 'Visualization/templates' 'demo/templates'             @('.html')
Copy-Subset 'Visualization/data'      'demo/data'                  @('.csv', '.json')

# --- single-file copies ----------------------------------------------------
$singles = @(
    @{ From = 'PS1_LLMParsing\intent_parser_prompt_v2.md';     To = 'prompts\intent_parser.md' },
    @{ From = 'PS1_LLMParsing\intent_parser_prompt.md';        To = 'prompts\intent_parser_v1.md' },
    @{ From = 'PS1_LLMParsing\clip_prompt_expander_prompt.md'; To = 'prompts\clip_prompt_expander.md' },
    @{ From = '1.3_Qwen3\prompt_generic.txt';                  To = 'prompts\qwen3vl_verification.txt' },
    @{ From = '8_Ablation_SemanticGrounded\README.md';         To = 'eval\ablation_elements\README.md' },
    @{ From = 'panoid-coordinates.csv';                        To = 'data\svi_index.csv' }
)
foreach ($single in $singles) {
    $from = Join-Path $SRC $single.From
    if (-not (Test-Path $from)) { Write-Warning "missing source: $($single.From)"; continue }
    $to = Join-Path $DST $single.To
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $to) | Out-Null
    Copy-Item -LiteralPath $from -Destination $to -Force
    Write-Host ("{0,-46} -> {1}" -f $single.From, $single.To)
}

Write-Host ''
$total = (Get-ChildItem $DST -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("repository size: {0:N1} MB" -f ($total / 1MB))
